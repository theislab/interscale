import math

import torch
import torch.nn as nn


class LinearLSEDecoder(nn.Module):
    """
    Adapted from: https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/linear.py#L50
    Date: 25.08.2025

    Applies a log-sum-exp transformation to the incoming data:
    y_g = log(sum_k exp(z_k * W_{k,g})) + b_g

    Parameters
    ----------
    n_input: int
        Number of input (latent) features.
    n_output: int
        Number of output features.
    """

    def __init__(self, n_input: int, n_output: int):
        super().__init__()
        # Weight and bias similar to Linear layer, but we handle them manually
        self.weight = nn.Parameter(torch.Tensor(n_output, n_input))
        self.bias = nn.Parameter(torch.Tensor(n_output))
        self.n_input = n_input
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize similar to nn.Linear
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / fan_in**0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def set_output_bias(self, values: torch.Tensor, weight_scale: float = 0.01) -> None:
        """Initialise the output bias to ``values``, one per output feature.

        This is the "predict a residual on the mean" parameterisation: with the bias holding the
        per-gene training mean, the decoder outputs ``mean + W z`` and therefore starts at the
        constant per-gene-mean predictor instead of at zero. The bias stays a normal learnable
        parameter -- this changes only where optimisation starts.

        Why it matters under cell masking: the target cell's input is a constant fill vector, so
        its latent is near-constant and the decoder would otherwise have to express the whole
        per-gene mean through it. Measured on melton25/node_reg, that failed badly -- val_r2 of
        -4.6 to -8.1 against a constant-predictor baseline of -0.0007. AMICI (Hong et al. 2025,
        azizilab/amici) solves the same problem structurally with
        ``prediction = ct_profiles[label] + residual``.

        Parameters
        ----------
        values : torch.Tensor
            Shape ``[n_output]``.
        weight_scale : float
            Multiply the final weight matrix by this factor, so the bias dominates the output at
            initialisation without the signal path being cut.

            Why scaling and not zeroing (two failures, in order):

            1. **Bias only (``weight_scale = 1``) is a near-no-op.** ||mu|| = 3.59 on melton25's
               log1p_norm while the default projection gives ||W z|| = 7.4-45.2, so the offset
               contributes 7-33% of the output. An arm initialised this way began at val_r2
               -14.82, indistinguishable from the no-offset arms' -15.02/-15.34/-14.63.
            2. **Zeroing (``weight_scale = 0``) STARVES the decoder.** It does not deadlock --
               measured over 12 epochs, ||W|| grows 0.000 -> 0.080 and the GCN moves more than in
               the unanchored case -- but 0.080 against an unanchored 3.03 is ~38x too small, so
               the output is still just the bias. The encoder learns and nothing it learns reaches
               the output. In the 150-epoch runs this showed up as arms pinned at the mean
               predictor that then *degraded*: `mse` -0.0129 +/- 0.0034 and `gnll`
               -0.0125 +/- 0.0029 were statistically indistinguishable, because neither loss could
               express anything.

            0.01 keeps ||W z|| at roughly 0.07-0.45 against the bias's 3.59 -- the bias leads by
            8-48x at step 0, while the random structure survives so symmetry is broken and
            gradients flow from the first step.
        """
        with torch.no_grad():
            self.bias.copy_(values.to(self.bias.device, self.bias.dtype))
            self.weight.mul_(weight_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch_size, n_input]
        Returns: [batch_size, n_output]
        """
        # contrib shape: [batch_size, n_input, n_output]
        contrib = x.unsqueeze(2) * self.weight.t().unsqueeze(0)

        # Apply log-sum-exp across latent dimension (dim=1)
        y = torch.logsumexp(contrib, dim=1) - math.log(self.n_input)  # [batch_size, n_output]

        # Add bias
        return y + self.bias


class LinearDecoder(nn.Module):
    """Applies an affine linear transformation to the incoming data: y = xA^T + b

    Parameters
    ----------
    n_input: int
        Number of input features.
    n_output: int
        Number of output features.
    """

    def __init__(
        self,
        n_input: int,
        n_output: int,
    ):
        super().__init__()
        self.decoder = nn.Linear(n_input, n_output)

    def set_output_bias(self, values: torch.Tensor, weight_scale: float = 0.01) -> None:
        """Initialise the output bias to ``values``, one per output feature.

        This is the "predict a residual on the mean" parameterisation: with the bias holding the
        per-gene training mean, the decoder outputs ``mean + W z`` and therefore starts at the
        constant per-gene-mean predictor instead of at zero. The bias stays a normal learnable
        parameter -- this changes only where optimisation starts.

        Why it matters under cell masking: the target cell's input is a constant fill vector, so
        its latent is near-constant and the decoder would otherwise have to express the whole
        per-gene mean through it. Measured on melton25/node_reg, that failed badly -- val_r2 of
        -4.6 to -8.1 against a constant-predictor baseline of -0.0007. AMICI (Hong et al. 2025,
        azizilab/amici) solves the same problem structurally with
        ``prediction = ct_profiles[label] + residual``.

        Parameters
        ----------
        values : torch.Tensor
            Shape ``[n_output]``.
        weight_scale : float
            Multiply the final weight matrix by this factor, so the bias dominates the output at
            initialisation without the signal path being cut.

            Why scaling and not zeroing (two failures, in order):

            1. **Bias only (``weight_scale = 1``) is a near-no-op.** ||mu|| = 3.59 on melton25's
               log1p_norm while the default projection gives ||W z|| = 7.4-45.2, so the offset
               contributes 7-33% of the output. An arm initialised this way began at val_r2
               -14.82, indistinguishable from the no-offset arms' -15.02/-15.34/-14.63.
            2. **Zeroing (``weight_scale = 0``) STARVES the decoder.** It does not deadlock --
               measured over 12 epochs, ||W|| grows 0.000 -> 0.080 and the GCN moves more than in
               the unanchored case -- but 0.080 against an unanchored 3.03 is ~38x too small, so
               the output is still just the bias. The encoder learns and nothing it learns reaches
               the output. In the 150-epoch runs this showed up as arms pinned at the mean
               predictor that then *degraded*: `mse` -0.0129 +/- 0.0034 and `gnll`
               -0.0125 +/- 0.0029 were statistically indistinguishable, because neither loss could
               express anything.

            0.01 keeps ||W z|| at roughly 0.07-0.45 against the bias's 3.59 -- the bias leads by
            8-48x at step 0, while the random structure survives so symmetry is broken and
            gradients flow from the first step.
        """
        with torch.no_grad():
            self.decoder.bias.copy_(values.to(self.decoder.bias.device, self.decoder.bias.dtype))
            self.decoder.weight.mul_(weight_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


class NonLinearDecoder(nn.Module):
    def __init__(
        self,
        n_input: int,
        n_output: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128]
        layers_dim = [n_input] + hidden_dims + [n_output]

        self.decoder = nn.Sequential(
            *[
                nn.Sequential(nn.Linear(n_in, n_out), nn.LayerNorm(n_out), nn.ReLU(), nn.Dropout(p=dropout))
                for n_in, n_out in zip(layers_dim[:-1], layers_dim[1:-1], strict=False)
            ],
            nn.Linear(layers_dim[-2], layers_dim[-1]),  # Final layer without activation
        )

    def set_output_bias(self, values: torch.Tensor, weight_scale: float = 0.01) -> None:
        """Initialise the output bias to ``values``, one per output feature.

        This is the "predict a residual on the mean" parameterisation: with the bias holding the
        per-gene training mean, the decoder outputs ``mean + W z`` and therefore starts at the
        constant per-gene-mean predictor instead of at zero. The bias stays a normal learnable
        parameter -- this changes only where optimisation starts.

        Why it matters under cell masking: the target cell's input is a constant fill vector, so
        its latent is near-constant and the decoder would otherwise have to express the whole
        per-gene mean through it. Measured on melton25/node_reg, that failed badly -- val_r2 of
        -4.6 to -8.1 against a constant-predictor baseline of -0.0007. AMICI (Hong et al. 2025,
        azizilab/amici) solves the same problem structurally with
        ``prediction = ct_profiles[label] + residual``.

        Parameters
        ----------
        values : torch.Tensor
            Shape ``[n_output]``.
        weight_scale : float
            Multiply the final weight matrix by this factor, so the bias dominates the output at
            initialisation without the signal path being cut.

            Why scaling and not zeroing (two failures, in order):

            1. **Bias only (``weight_scale = 1``) is a near-no-op.** ||mu|| = 3.59 on melton25's
               log1p_norm while the default projection gives ||W z|| = 7.4-45.2, so the offset
               contributes 7-33% of the output. An arm initialised this way began at val_r2
               -14.82, indistinguishable from the no-offset arms' -15.02/-15.34/-14.63.
            2. **Zeroing (``weight_scale = 0``) STARVES the decoder.** It does not deadlock --
               measured over 12 epochs, ||W|| grows 0.000 -> 0.080 and the GCN moves more than in
               the unanchored case -- but 0.080 against an unanchored 3.03 is ~38x too small, so
               the output is still just the bias. The encoder learns and nothing it learns reaches
               the output. In the 150-epoch runs this showed up as arms pinned at the mean
               predictor that then *degraded*: `mse` -0.0129 +/- 0.0034 and `gnll`
               -0.0125 +/- 0.0029 were statistically indistinguishable, because neither loss could
               express anything.

            0.01 keeps ||W z|| at roughly 0.07-0.45 against the bias's 3.59 -- the bias leads by
            8-48x at step 0, while the random structure survives so symmetry is broken and
            gradients flow from the first step.
        """
        final = self.decoder[-1]
        with torch.no_grad():
            final.bias.copy_(values.to(final.bias.device, final.bias.dtype))
            final.weight.mul_(weight_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)
