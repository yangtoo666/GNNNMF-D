import itertools
import os

import librosa
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import numpy as np
import torchaudio

from gnnnmf import Gnnnmfatt
ssmodel = Gnnnmfatt.load_model('D:\\ygt\\sdemodelV1\\checkpointbest\\final.path.tar')
for param in ssmodel.parameters():
    param.requires_grad = False
ssmodel.eval().cuda()  # 确保所有层处于确定性模式


def stft(x, n_fft=512, hop_length=128):
    # 计算需要填充的长度（使总长度成为hop_length的整数倍）
    orig_len = x.shape[-1]
    pad_len = (orig_len // hop_length + 1) * hop_length - orig_len if orig_len % hop_length != 0 else 0

    # 在时域信号末尾补零 [B, ... , T] -> [B, ... , T + pad_len]
    x_padded = torch.nn.functional.pad(x, (0, pad_len))

    # 执行STFT并返回填充长度用于后续截断
    return torch.stft(x_padded, n_fft, hop_length, return_complex=True), orig_len


def istft(x, orig_len, n_fft=512, hop_length=128):
    # 执行逆变换并截断到原始长度
    signal = torch.istft(x, n_fft, hop_length, return_complex=False)
    return signal[..., :orig_len]  # [B, ... , T] -> [B, ... , orig_len]


class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = avg_out + max_out
        return x * out.view(b, c, 1, 1)


class ConcatChannels(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv5x5 = nn.Conv2d(4, 16, (5, 5), padding=2)  # 输入通道4，输出16
        self.conv3x3 = nn.Conv2d(4, 16, (3, 3), padding=1)  # 输入通道4，输出16

    def forward(self, x):
        out5 = self.conv5x5(x)  #  [B,16,F,T]
        out3 = self.conv3x3(x)  #  [B,16,F,T]
        return torch.cat([out5, out3], dim=1)  #  [B,32,F,T]

class ScoreEstimator(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.n_fft = 512
        self.hop_length = 128


        self.attention = nn.Sequential(
            nn.Conv2d(1, 16, 1),  # 空间注意力
            nn.ReLU(),
            ChannelAttention(16),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )

        # [B, 2*num_speakers, freq_bins, time_frames]
        self.net = nn.Sequential(
            ConcatChannels(),

            nn.Conv2d(32, 32, (3, 3), padding=1),  # 保持[H,W]
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 32, (1, 1)),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 4, (5, 5), padding=2)
        )

    def forward(self, input):
        #  [B, num_speakers, T]
        batch_size, num_speakers, time_len = input.shape


        s_list = []
        for i in range(num_speakers):
            #  [B, T] -> [B, 2, freq, time]
            X, orig_len = stft(input[:, i])  # 接收填充长度
            x = torch.stack([X.real, X.imag], dim=1)
            s_list.append(x)

        #  [B, num_speakers, 2, freq, time]
        s = torch.stack(s_list, dim=1)
        s_flat = s.view(s.size(0), -1, *s.shape[3:])  # 正确合并说话人和通道维度


        B, C, F, T = s_flat.shape

        attn_input = s_flat.view(B * C, 1, F, T)  # [B*C, 1, F, T]


        spatial_attn = self.attention(attn_input)  # [B*C, 1, F, T]
        attended = attn_input * spatial_attn+spatial_attn


        attended = attended.view(B, C, F, T)

        base_out = self.net(attended).view(s.shape)+s

        output_list = []
        for i in range(num_speakers):
            X = torch.complex(base_out[:, i, 0], base_out[:, i, 1])
            output_list.append(istft(X, time_len ).unsqueeze(1))

        # [B, num_speakers, T]
        return torch.cat(output_list, dim=1)

class VPSDE_Model(nn.Module):
    def __init__(self,  num_steps=15, num_speakers=2):
        super().__init__()
        self.sep_model = ssmodel
        self.score_estimator = ScoreEstimator()
        self.num_steps = num_steps
        self.num_speakers = num_speakers


        self.betas = self.get_independent_betas(
            num_steps=num_steps,
            num_speakers=num_speakers,
            max_beta=5e-3,
            min_beta=1e-6
        )



    def get_independent_betas(self, num_steps, num_speakers, max_beta, min_beta):
        """
            VP-SDE标准调度（基于alpha_bar的闭式解）
            返回形状: [num_steps, num_speakers]
        """
        betas = torch.zeros(num_steps, num_speakers)
        for i in range(num_speakers):

            t = torch.linspace(0, 1, num_steps)
            alpha_bar = torch.cos((t + 0.05) / 1.05 * torch.pi / 2).pow(2)
            beta = 1 - (alpha_bar[1:] / alpha_bar[:-1])
            beta = torch.clamp(beta, min_beta, max_beta)


            betas[:num_steps - 1, i] = beta
            betas[num_steps - 1, i] = min_beta
        return betas

    @staticmethod
    def freq_domain_noise(signal, beta_t):
        batch_size, num_speakers, time_len = signal.shape
        signal = signal.view(-1, time_len)
        n_fft = 512
        hop_length = n_fft // 4

        spec, pad_len = stft(signal, n_fft, hop_length)  # 获取填充长度
        # spec = torch.stft(signal, n_fft, hop_length, return_complex=True)
        mag = torch.abs(spec)
        phase = torch.angle(spec)


        beta_t = beta_t.view(batch_size, num_speakers, 1, 1)
        beta_t = beta_t.repeat(1, 1, mag.shape[1], 1)
        beta_t = beta_t.view(-1, *beta_t.shape[2:])


        mag_noise = torch.randn_like(mag) * torch.sqrt(beta_t) * mag.mean()
        phase_noise = 0.1 * torch.sqrt(beta_t) * torch.randn_like(phase)

        # 修改ISTFT调用
        noisy_audio = istft(
            mag_noise * torch.exp(1j * phase_noise),
            orig_len=time_len,
            n_fft=n_fft,
            hop_length=hop_length
        ).unsqueeze(1)

        return noisy_audio.view(batch_size, num_speakers, -1)



    def sde_sampling(self, s_init, num_steps=None):

        s = s_init.clone().cuda()

        # 新增结构化噪声参数
        directional_noise_ratio = 0.5
        noise_decay_rate = 0.99
        noise_scale = 0.01
        for t in range(num_steps):
            beta_per_speaker = self.betas[t].cuda().view(1, -1, 1)

            # 计算当前分数
            with torch.enable_grad():
                s.requires_grad_(True)
                score = self.score_estimator(s)
                # grad_norm = torch.norm(score, p=2).detach()


            directional_weight = directional_noise_ratio * (noise_decay_rate ** t)
            random_weight = torch.sqrt(1 - torch.tensor(directional_weight ** 2).to(s.device))



            random_noise = random_weight * self.freq_domain_noise(s, beta_per_speaker)
            structured_noise = random_noise


            beta = beta_per_speaker



            deterministic_step =  score * beta
            stochastic_step = torch.sqrt(2 * beta) * noise_scale * structured_noise
            s = s + deterministic_step + stochastic_step

        return s


    def forward(self, x, s_gt=None, num_iterations=2000, optimizer=None):

        with torch.no_grad():
            s_init = self.sep_model(x)
        return self.inference(s_init, x)

        # if self.training and s_gt is not None:
        #     return self.train_loop(x, s_gt, s_init, num_iterations, optimizer)
        # else:
        #     return self.inference(s_init, x)

    def train_loop(self, x, s_gt, s_init, num_iterations, optimizer):


        with torch.no_grad():
            s_init = self.sep_model(x)



        for iter in range(num_iterations):

            with torch.no_grad():

                t = torch.randint(0, len(self.betas), (1,)).item()

                current_betas = self.betas[[t]].cuda()

                # # 单步SDE迭代
                s_samples = self.sde_sampling(
                    # score_estimator=self.score_estimator,
                    s_init=s_init,
                    # betas=current_betas,
                    num_steps=1
                )


            loss =  VPSDE_Model.dsm_loss(x, self.score_estimator, s_samples.detach(), s_gt, beta_t=current_betas)  # 双重保险# 训练时需要真值计算损失

            optimizer.zero_grad()
            loss.backward()


            torch.nn.utils.clip_grad_norm_(self.score_estimator.parameters(), max_norm=1)

            if iter % 500== 0:
                torch.cuda.empty_cache()



        # 返回训练后的分数估计器

        return self.score_estimator, s_init

    def inference(self, s_init, x):

        # 纯SDE采样迭代
        with torch.no_grad():
            s_init1= self.sde_sampling(
                # score_estimator=self.score_estimator,
                s_init=s_init,
                # betas=self.betas,
                num_steps=len(self.betas)  # 每个迭代步的子步数
            )

        return s_init1



    @staticmethod
    def si_snr(estimate, target, eps=1e-8):
        # 维度保持 [B, 1, T]
        target = target - target.mean(dim=-1, keepdim=True)
        estimate = estimate - estimate.mean(dim=-1, keepdim=True)

        # 计算能量比
        target_energy = (target ** 2).sum(dim=-1, keepdim=True) + eps
        proj = torch.sum(estimate * target, dim=-1, keepdim=True) * target / target_energy

        # 计算SNR
        noise = estimate - proj
        snr = 10 * torch.log10((proj ** 2).sum(dim=-1) / (noise ** 2).sum(dim=-1) + eps)
        return torch.mean(snr)



    @staticmethod
    def dsm_loss(x, score_estimator, s_samples, s_gt, beta_t=None):

        noise =  VPSDE_Model.freq_domain_noise(s_samples, beta_t)

        s_noisy = s_samples + noise


        s_noisy.requires_grad_(True)

        s_noisy_1, s_noisy_2 = s_noisy.chunk(2, dim=1)
        s_gt_1, s_gt_2 = s_gt.chunk(2, dim=1)

        loss_11 =  VPSDE_Model.si_snr(s_noisy_1, s_gt_1) + VPSDE_Model.si_snr(s_noisy_2, s_gt_2)
        loss_12 = VPSDE_Model.si_snr(s_noisy_1, s_gt_2) + VPSDE_Model.si_snr(s_noisy_2, s_gt_1)
        si_snr_loss = max(loss_11, loss_12)
        priori_score, = torch.autograd.grad(si_snr_loss, s_noisy, create_graph=True)


        with torch.enable_grad():

            sum_signals = s_noisy_1 + s_noisy_2
            x_mix = x

            n_fft = 512
            hop_length = n_fft // 4


            sum_stft = torch.stft(sum_signals.squeeze(1), n_fft, hop_length, return_complex=True)
            mix_stft = torch.stft(x_mix.squeeze(1), n_fft, hop_length, return_complex=True)


            mag_loss = torch.mean(torch.abs(torch.abs(sum_stft) - torch.abs(mix_stft)) ** 2)

            recon_loss = mag_loss


            likelihood_score = torch.autograd.grad(recon_loss, s_noisy, retain_graph=True)[0]


        theory_score = priori_score.detach() - likelihood_score.detach()

        predicted_score = score_estimator(s_noisy)

        loss = torch.mean((predicted_score - theory_score) ** 2)
        
        loss =10*torch.log10(loss + 1e-8)
        
        return loss

    @classmethod
    def load_model(cls, path):
        package = torch.load(path, map___cpLocation=lambda storage, loc: storage)
        model = cls.load_model_from_package(package)
        return model

    @classmethod
    def load_model_from_package(cls, package):

        model = cls(
            num_steps=package['num_steps'],
            num_speakers=package['num_speakers']
        )
        model.load_state_dict(package['state_dict'])
        return model

    @staticmethod
    def serialize(model, optimizer, epoch, tr_loss=None, cv_loss=None):
        package = {
            # 保存基础配置参数
            'num_steps': model.num_steps,
            'num_speakers': model.num_speakers,

            # 保存当前模型状态
            'state_dict': model.state_dict(),

            'optim_dict': optimizer.state_dict(),
            'epoch': epoch
        }

        # 可选训练状态保存
        if tr_loss is not None:
            package['tr_loss'] = tr_loss
            package['cv_loss'] = cv_loss

        return package
# ... 保持原dsm_loss实现不变 ...

# 修改测试代码部分
if __name__ == "__main__":
    from evaluate import cal_SISNRi as calculate_si_snr
    # 生成模拟数据
    def load_wav_files(dir_path, target_length=10240):
        """从指定目录加载wav文件并预处理"""

        waveforms = []
        for file in os.listdir(dir_path):
            if file.endswith(".wav"):
                path = os.path.join(dir_path, file)
                # 加载音频
                wave, sr = torchaudio.load(path)
                # 转为单声道
                wave = torch.mean(wave, dim=0)
                # 重采样到8kHz
                if sr != 8000:
                    wave = torchaudio.transforms.Resample(sr, 8000)(wave)
                # 裁剪/填充到目标长度
                if wave.shape[0] > target_length:
                    wave = wave[:target_length]
                else:
                    wave = torch.nn.functional.pad(wave, (0, target_length - wave.shape[0]))
                waveforms.append(wave.unsqueeze(0).unsqueeze(0))  # [B, 1, T]

        return torch.cat(waveforms, dim=0)
        # 测试参数


    clean_dir = "C:\\dataset\\min\\tt\\sgt"  # 替换为真实路径
    mixed_dir = "C:\\dataset\\min\\tt\\x"  # 替换为真实路径
    s_gt = load_wav_files(clean_dir).cuda()  # 干净语音
    x = load_wav_files(mixed_dir).cuda()  # 混合语音
    s_gt = s_gt.permute(1, 0, 2)
    print(x.shape,s_gt.shape)
    # 初始化模型
    vpsde_model = VPSDE_Model().cuda()

    # 新增参数量统计
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"ScoreEstimator 参数量: {count_parameters(vpsde_model.score_estimator) / 1e6:.2f} M")

