import torch
from torch import nn
import torch.nn.functional as F


class GRUDecoder(nn.Module):
    """
    Defines the GRU decoder.

    This class combines day-specific input layers, an optional mel-style EEG
    frontend, a GRU, and an output classification layer.
    """

    def __init__(
        self,
        neural_dim,
        n_units,
        n_days,
        n_classes,
        rnn_dropout=0.0,
        input_dropout=0.0,
        n_layers=5,
        patch_size=0,
        patch_stride=0,
        feature_extractor=None,
    ):
        super().__init__()

        self.raw_neural_dim = neural_dim
        self.n_units = n_units
        self.n_classes = n_classes
        self.n_layers = n_layers
        self.n_days = n_days
        self.rnn_dropout = rnn_dropout
        self.input_dropout = input_dropout
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.eps = 1e-6

        self.feature_cfg = self._build_feature_config(feature_extractor)
        self.use_mel_frontend = self.feature_cfg["enabled"]
        self.feature_stack_factor = self._get_stack_factor()
        self.feature_reduction_factor = self._get_reduction_factor()
        self.neural_dim = (
            self.raw_neural_dim * self.feature_stack_factor * self.feature_reduction_factor
        )

        if self.use_mel_frontend:
            mel_fb = self._build_mel_filterbank(
                sr=self.feature_cfg["sample_rate"],
                n_fft=self.feature_cfg["n_fft"],
                n_mels=self.feature_cfg["n_mels"],
                fmin=self.feature_cfg["fmin"],
                fmax=self.feature_cfg["fmax"],
            )
            self.register_buffer("mel_fb", mel_fb)
            self.register_buffer(
                "mel_window",
                torch.hamming_window(self.feature_cfg["win_length"], periodic=False),
            )

        self.day_layer_activation = nn.Softsign()
        self.day_weights = nn.ParameterList(
            [nn.Parameter(torch.eye(self.neural_dim)) for _ in range(self.n_days)]
        )
        self.day_biases = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, self.neural_dim)) for _ in range(self.n_days)]
        )
        self.day_layer_dropout = nn.Dropout(input_dropout)

        self.input_size = self.neural_dim
        if self.patch_size > 0:
            self.input_size *= self.patch_size

        self.gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=self.n_units,
            num_layers=self.n_layers,
            dropout=self.rnn_dropout,
            batch_first=True,
            bidirectional=False,
        )

        for name, param in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)

        self.out = nn.Linear(self.n_units, self.n_classes)
        nn.init.xavier_uniform_(self.out.weight)

        h0 = nn.init.xavier_uniform_(torch.zeros(1, 1, self.n_units))
        self.register_buffer("h0", h0)

    def _build_feature_config(self, feature_extractor):
        cfg = dict(feature_extractor or {})

        sample_rate = float(cfg.get("sample_rate", 50.0))
        win_length = int(cfg.get("win_length", 8))
        hop_length = int(cfg.get("hop_length", 2))
        n_fft = int(cfg.get("n_fft", max(32, win_length)))
        n_mels = int(cfg.get("n_mels", 16))
        fmin = float(cfg.get("fmin", 0.0))
        default_fmax = max(sample_rate / 2.0 - 1e-3, fmin + 1e-3)
        fmax = float(cfg.get("fmax", default_fmax))

        cfg["enabled"] = bool(cfg.get("enabled", False))
        cfg["sample_rate"] = sample_rate
        cfg["win_length"] = max(2, win_length)
        cfg["hop_length"] = max(1, hop_length)
        cfg["n_fft"] = max(cfg["win_length"], n_fft)
        cfg["n_mels"] = max(4, n_mels)
        cfg["fmin"] = max(0.0, min(fmin, sample_rate / 2.0 - 1e-3))
        cfg["fmax"] = max(cfg["fmin"] + 1e-3, min(fmax, sample_rate / 2.0 - 1e-3))
        cfg["preemphasis"] = float(cfg.get("preemphasis", 0.0))
        cfg["input_normalization"] = str(cfg.get("input_normalization", "none")).lower()
        cfg["log_scaling"] = str(cfg.get("log_scaling", "channel_max")).lower()
        cfg["post_normalization"] = str(cfg.get("post_normalization", "rescale")).lower()
        cfg["post_normalization_axis"] = str(
            cfg.get("post_normalization_axis", "time")
        ).lower()
        cfg["delta_order"] = max(0, int(cfg.get("delta_order", 2)))
        cfg["stack_deltas"] = bool(cfg.get("stack_deltas", True))
        cfg["delta_window"] = max(1, int(cfg.get("delta_window", 2)))
        cfg["mel_bin_reduction"] = str(cfg.get("mel_bin_reduction", "mean")).lower()
        cfg["power"] = float(cfg.get("power", 2.0))
        return cfg

    def _get_stack_factor(self):
        if not self.use_mel_frontend:
            return 1
        if self.feature_cfg["delta_order"] <= 0:
            return 1
        if self.feature_cfg["stack_deltas"]:
            return self.feature_cfg["delta_order"] + 1
        return 1

    def _get_reduction_factor(self):
        if not self.use_mel_frontend:
            return 1
        if self.feature_cfg["mel_bin_reduction"] == "mean_std":
            return 2
        return 1

    def _hz_to_mel(self, hz):
        hz = torch.as_tensor(hz, dtype=torch.float32)
        return 2595.0 * torch.log10(1.0 + hz / 700.0)

    def _mel_to_hz(self, mel):
        mel = torch.as_tensor(mel, dtype=torch.float32)
        return 700.0 * (10 ** (mel / 2595.0) - 1.0)

    def _build_mel_filterbank(self, sr, n_fft, n_mels, fmin, fmax):
        device = torch.device("cpu")
        low_mel = self._hz_to_mel(torch.tensor(fmin, device=device))
        high_mel = self._hz_to_mel(torch.tensor(fmax, device=device))

        mel_points = torch.linspace(low_mel, high_mel, n_mels + 2, device=device)
        hz_points = self._mel_to_hz(mel_points)
        bins = torch.floor((n_fft + 1) * hz_points / sr).long()

        max_bin = n_fft // 2
        bins = bins.clamp(min=0, max=max_bin)
        fb = torch.zeros(n_mels, max_bin + 1, device=device)

        for m in range(1, n_mels + 1):
            left = bins[m - 1].item()
            center = max(bins[m].item(), left + 1)
            right = max(bins[m + 1].item(), center + 1)
            right = min(right, max_bin)
            center = min(center, right - 1)

            for k in range(left, center):
                fb[m - 1, k] = (k - left) / max(center - left, 1)
            for k in range(center, right + 1):
                fb[m - 1, k] = (right - k) / max(right - center, 1)

        return fb

    def _normalize_raw_signal(self, x):
        method = self.feature_cfg["input_normalization"]
        if method == "none":
            return x
        if method == "zscore":
            mean = x.mean(dim=1, keepdim=True)
            std = x.std(dim=1, keepdim=True).clamp_min(self.eps)
            return (x - mean) / std
        if method == "mean_center":
            return x - x.mean(dim=1, keepdim=True)
        if method == "maxabs":
            scale = x.abs().amax(dim=1, keepdim=True).clamp_min(self.eps)
            return x / scale
        if method == "minmax":
            min_val = x.amin(dim=1, keepdim=True)
            max_val = x.amax(dim=1, keepdim=True)
            return (x - min_val) / (max_val - min_val).clamp_min(self.eps)
        if method == "robust":
            median = x.median(dim=1, keepdim=True).values
            q1 = torch.quantile(x, 0.25, dim=1, keepdim=True)
            q3 = torch.quantile(x, 0.75, dim=1, keepdim=True)
            return (x - median) / (q3 - q1).clamp_min(self.eps)
        if method == "l2":
            norm = torch.linalg.norm(x, dim=1, keepdim=True).clamp_min(self.eps)
            return x / norm
        raise ValueError(f"Unsupported input_normalization: {method}")

    def _compute_delta(self, features):
        width = self.feature_cfg["delta_window"]
        denom = 2.0 * sum(i * i for i in range(1, width + 1))
        padded = F.pad(features, (width, width), mode="replicate")
        delta = torch.zeros_like(features)
        time_dim = features.shape[-1]

        for i in range(1, width + 1):
            forward = padded[..., width + i:width + i + time_dim]
            backward = padded[..., width - i:width - i + time_dim]
            delta = delta + i * (forward - backward)

        return delta / max(denom, self.eps)

    def _apply_log_scaling(self, mel_spec):
        method = self.feature_cfg["log_scaling"]
        if method == "none":
            return torch.log1p(mel_spec)
        if method == "channel_max":
            denom = mel_spec.amax(dim=(2, 3), keepdim=True).clamp_min(self.eps)
            return torch.log1p(mel_spec / denom)
        if method == "global_max":
            denom = mel_spec.amax(dim=(1, 2, 3), keepdim=True).clamp_min(self.eps)
            return torch.log1p(mel_spec / denom)
        if method == "db":
            return 10.0 * torch.log10(mel_spec.clamp_min(self.eps))
        raise ValueError(f"Unsupported log_scaling: {method}")

    def _normalize_feature_tensor(self, features):
        method = self.feature_cfg["post_normalization"]
        if method == "none":
            return features

        axis = self.feature_cfg["post_normalization_axis"]
        reduce_dims = (1,) if axis == "time" else (1, 4)

        if method == "rescale":
            std = features.std(dim=reduce_dims, keepdim=True).clamp_min(self.eps)
            return features / std
        if method == "zscore":
            mean = features.mean(dim=reduce_dims, keepdim=True)
            std = features.std(dim=reduce_dims, keepdim=True).clamp_min(self.eps)
            return (features - mean) / std
        if method == "maxabs":
            scale = features.abs().amax(dim=reduce_dims, keepdim=True).clamp_min(self.eps)
            return features / scale
        if method == "minmax":
            min_val = features.amin(dim=reduce_dims, keepdim=True)
            max_val = features.amax(dim=reduce_dims, keepdim=True)
            return (features - min_val) / (max_val - min_val).clamp_min(self.eps)
        raise ValueError(f"Unsupported post_normalization: {method}")

    def _reduce_mel_bins(self, features):
        reduction = self.feature_cfg["mel_bin_reduction"]
        if reduction == "mean":
            reduced = features.mean(dim=-1)
        elif reduction == "rms":
            reduced = torch.sqrt(torch.mean(features.square(), dim=-1) + self.eps)
        elif reduction == "max":
            reduced = features.amax(dim=-1)
        elif reduction == "mean_std":
            mean = features.mean(dim=-1)
            std = features.std(dim=-1)
            reduced = torch.cat([mean, std], dim=3)
        else:
            raise ValueError(f"Unsupported mel_bin_reduction: {reduction}")

        return reduced.reshape(reduced.shape[0], reduced.shape[1], -1)

    def compute_mel_features(self, x):
        batch_size, time_steps, channels = x.shape
        if time_steps < self.feature_cfg["win_length"]:
            raise ValueError(
                f"Input time length T={time_steps} is smaller than "
                f"win_length={self.feature_cfg['win_length']}"
            )

        x = self._normalize_raw_signal(x)

        preemphasis = self.feature_cfg["preemphasis"]
        if preemphasis > 0:
            emphasized = torch.empty_like(x)
            emphasized[:, 0, :] = x[:, 0, :]
            emphasized[:, 1:, :] = x[:, 1:, :] - preemphasis * x[:, :-1, :]
            x = emphasized

        frames = x.unfold(
            dimension=1,
            size=self.feature_cfg["win_length"],
            step=self.feature_cfg["hop_length"],
        )
        frames = frames.permute(0, 1, 3, 2).contiguous()
        frames = frames * self.mel_window.view(1, 1, -1, 1)

        spec = torch.fft.rfft(frames, n=self.feature_cfg["n_fft"], dim=2).abs()
        if self.feature_cfg["power"] != 1.0:
            spec = spec.pow(self.feature_cfg["power"])

        mel_spec = torch.einsum("bfnd,mn->bfmd", spec, self.mel_fb)
        mel_spec = mel_spec.permute(0, 3, 2, 1).contiguous().clamp_min(self.eps)
        mel_features = self._apply_log_scaling(mel_spec)

        flattened = mel_features.reshape(
            batch_size * channels,
            mel_features.shape[2],
            mel_features.shape[3],
        )
        feature_list = [flattened]
        delta_feature = flattened
        for _ in range(self.feature_cfg["delta_order"]):
            delta_feature = self._compute_delta(delta_feature)
            feature_list.append(delta_feature)

        if self.feature_cfg["stack_deltas"]:
            stacked = torch.stack(feature_list, dim=1)
        else:
            stacked = feature_list[-1].unsqueeze(1)

        stacked = stacked.view(
            batch_size,
            channels,
            stacked.shape[1],
            stacked.shape[2],
            stacked.shape[3],
        )
        stacked = stacked.permute(0, 4, 1, 2, 3).contiguous()
        stacked = self._normalize_feature_tensor(stacked)
        return self._reduce_mel_bins(stacked)

    def _frontend_out_lengths(self, lengths):
        if not self.use_mel_frontend:
            return lengths
        return torch.div(
            lengths - self.feature_cfg["win_length"],
            self.feature_cfg["hop_length"],
            rounding_mode="floor",
        ) + 1

    def _patch_out_lengths(self, lengths):
        if self.patch_size > 0:
            return torch.div(
                lengths - self.patch_size,
                self.patch_stride,
                rounding_mode="floor",
            ) + 1
        return lengths

    def forward(
        self,
        x,
        day_idx,
        input_lengths=None,
        states=None,
        return_state=False,
        return_output_lengths=False,
    ):
        output_lengths = input_lengths

        if self.use_mel_frontend:
            x = self.compute_mel_features(x)
            if output_lengths is not None:
                output_lengths = self._frontend_out_lengths(output_lengths)

        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)

        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)

        if self.input_dropout > 0:
            x = self.day_layer_dropout(x)

        if self.patch_size > 0:
            x = x.unsqueeze(1)
            x = x.permute(0, 3, 1, 2)

            x_unfold = x.unfold(3, self.patch_size, self.patch_stride)
            x_unfold = x_unfold.squeeze(2)
            x_unfold = x_unfold.permute(0, 2, 3, 1)

            x = x_unfold.reshape(x.size(0), x_unfold.size(1), -1)

            if output_lengths is not None:
                output_lengths = self._patch_out_lengths(output_lengths)

        if states is None:
            states = self.h0.expand(self.n_layers, x.shape[0], self.n_units).contiguous()

        output, hidden_states = self.gru(x, states)
        logits = self.out(output)

        if return_state and return_output_lengths:
            return logits, hidden_states, output_lengths
        if return_state:
            return logits, hidden_states
        if return_output_lengths:
            return logits, output_lengths
        return logits
