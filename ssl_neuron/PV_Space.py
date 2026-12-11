# pv_manifold_k.py
# Fully aligned with PVNN paper notation: using curvature K (where K < 0).
# Ref: "Proper Velocity Neural Networks" (ICLR 2026 submission)
from __future__ import annotations
import math
import typing as T
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from geomstats.geometry.hyperboloid import Hyperboloid
from geomstats.learning.frechet_mean import FrechetMean


TINY = 1e-15
EPS = {torch.float32: 1e-6, torch.float64: 1e-12}
def _eps(x: torch.Tensor) -> float: return EPS.get(x.dtype, 1e-12)

_JIT_DISABLED = os.getenv("PVNN_DISABLE_JIT", "0") == "1"
_script = (lambda fn: fn) if _JIT_DISABLED else torch.jit.script


@_script
def _pv_beta(x: torch.Tensor, k: float, tiny: float) -> torch.Tensor:
    x2 = (x * x).sum(dim=-1, keepdim=True)
    denom = torch.sqrt(1.0 - k * x2)
    return 1.0 / denom.clamp_min(tiny)


@_script
def _pv_gyro_add(x: torch.Tensor, y: torch.Tensor, k: float, neg_k: float, tiny: float = TINY) -> torch.Tensor:
    b_x = _pv_beta(x, k, tiny)
    b_y = _pv_beta(y, k, tiny)
    xy = (x * y).sum(dim=-1, keepdim=True)
    neg_k_xy = neg_k * xy
    term1 = (b_x / (1.0 + b_x)) * neg_k_xy
    term2 = (1.0 / b_y) - 1.0
    coef = term1 + term2
    return x + y + coef * x
#s=1/sqrt(-k)

@_script
def _pv_gyro_scalar_mul(
    x: torch.Tensor,
    r: torch.Tensor,
    s: float,
    eps: float,
    zmax: float,
) -> torch.Tensor:
    x_norm = torch.norm(x, p=2, dim=-1, keepdim=True)
    arg_asinh = x_norm / s
    term = r * torch.asinh(arg_asinh)
    if zmax > 0:
        term = torch.clamp(term, -zmax, zmax)
    res_mag = s * torch.sinh(term)
    scale = res_mag / x_norm.clamp_min(eps)
    return scale * x


@_script
def _pv_expmap0(v: torch.Tensor, s: float, eps: float) -> torch.Tensor:
    r = torch.norm(v, p=2, dim=-1, keepdim=True)
    coef = torch.sinh(r / s) / (r / s).clamp_min(eps)
    return coef * v


@_script
def _pv_logmap0(y: torch.Tensor, s: float, eps: float) -> torch.Tensor:
    s_norm = torch.norm(y, p=2, dim=-1, keepdim=True)
    coef = torch.asinh(s_norm / s) / (s_norm / s).clamp_min(eps)
    return coef * y


@_script
def _pv_dist0(y: torch.Tensor, s: float) -> torch.Tensor:
    s_norm = torch.norm(y, p=2, dim=-1, keepdim=True)
    return s * torch.asinh(s_norm / s)


@_script
def _pv_gyro_neg(x: torch.Tensor) -> torch.Tensor:
    return -x


@_script
def _pv_dist(x: torch.Tensor, y: torch.Tensor, k: float, neg_k: float, s: float, tiny: float=TINY) -> torch.Tensor:
    z = _pv_gyro_add(_pv_gyro_neg(x), y, k, neg_k, tiny)
    b_z = _pv_beta(z, k, tiny)
    p = (b_z / (1.0 + b_z)) * z
    r = torch.norm(p, p=2, dim=-1, keepdim=True)
    arg = torch.clamp(r / s, max=1.0 - 1e-7)
    return 2.0 * s * torch.atanh(arg)


@_script
def _pv_log_map(x: torch.Tensor, y: torch.Tensor, k: float, neg_k: float, s: float, tiny: float) -> torch.Tensor:
    z_pv = _pv_gyro_add(_pv_gyro_neg(x), y, k, neg_k, tiny)
    r_z = torch.norm(z_pv, p=2, dim=-1, keepdim=True).clamp_min(tiny)
    d_xy = _pv_dist(x, y, k, neg_k, s, tiny)
    sigma = d_xy / r_z
    sigma = torch.where(d_xy < tiny, torch.ones_like(sigma), sigma)
    b_x = _pv_beta(x, k, tiny)
    tau_coef = (neg_k * b_x / (1.0 + b_x)) * sigma
    dot_x_z = (x * z_pv).sum(dim=-1, keepdim=True)
    return sigma * z_pv + tau_coef * dot_x_z * x


@_script
def _pv_exp_map(x: torch.Tensor, v: torch.Tensor, k: float, neg_k: float, sqrt_neg_k: float, tiny: float) -> torch.Tensor:
    dot_x_v = (x * v).sum(dim=-1, keepdim=True)
    b_x = _pv_beta(x, k, tiny)
    norm_sq = (v * v).sum(dim=-1, keepdim=True) + k * (b_x ** 2) * (dot_x_v ** 2)
    norm_v_x = torch.sqrt(norm_sq.clamp_min(tiny))
    coef1 = b_x / (1.0 + b_x)
    coef2 = k * (b_x ** 3) / ((1.0 + b_x) ** 2)
    dpi_v = coef1 * v + coef2 * dot_x_v * x
    norm_dpi = torch.norm(dpi_v, p=2, dim=-1, keepdim=True).clamp_min(tiny)
    dir_dpi = dpi_v / norm_dpi
    arg = sqrt_neg_k * ((1.0 + b_x) / b_x) * norm_dpi
    u_mag = (1.0 / sqrt_neg_k) * torch.sinh(arg)
    u = u_mag * dir_dpi
    return _pv_gyro_add(x, u, k, neg_k, tiny)


@_script
def _pv_proj_tan(v: torch.Tensor, max_norm: float, eps: float) -> torch.Tensor:
    r = torch.norm(v, p=2, dim=-1, keepdim=True).clamp_min(eps)
    return torch.clamp(max_norm / r, max=1.0) * v


@_script
def _pv_proj(x: torch.Tensor, max_norm: float, eps: float) -> torch.Tensor:
    if max_norm <= 0.0:
        return x
    norm = torch.norm(x, p=2, dim=-1, keepdim=True).clamp_min(eps)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return scale * x
@_script
def _pv_Lorentz_prod(x: torch.Tensor, y: torch.Tensor, k: float, tiny: float) -> torch.Tensor:
    """
    Computes the Lorentzian inner product in PV space.
    <x, y>_L =  x_0 * y_0 - sum_{i=1}^{d} x_i * y_i
    where x_0 = sqrt( ||x||^2-1/k ) and y_0 = sqrt( ||y||^2-1/k )
    """
    x_sq = (x * x).sum(dim=-1, keepdim=True)
    y_sq = (y * y).sum(dim=-1, keepdim=True)
    x0 = torch.sqrt(x_sq-1/k).clamp_min(tiny)
    y0 = torch.sqrt( y_sq-1/k).clamp_min(tiny)
    return x0 * y0 - (x * y).sum(dim=-1, keepdim=True)
def _pv_Lorentz_norm(x: torch.Tensor, k: float, tiny: float):
    return torch.sqrt(torch.clamp(torch.abs(_pv_Lorentz_prod(x, x, k, tiny)), min=tiny))
def _pv_geodesic_mid(x: torch.Tensor, y: torch.Tensor, alpha: float, k: float, neg_k: float, s: float, tiny: float) -> torch.Tensor:
    return _pv_exp_map(x, _pv_log_map(x, y, k, neg_k, s, tiny) * alpha, k, neg_k, np.sqrt(neg_k), tiny)
# ---------- Core Factors ----------
def beta(x: torch.Tensor, k: float) -> torch.Tensor:
    """
    Relativistic beta factor: beta_x = 1 / sqrt(1 - K ||x||^2)
    [cite_start][cite: 174, 3360]
    Note: k is negative, so this behaves like 1/sqrt(1 + |K|x^2).
    """
    return _pv_beta(x, k, TINY)

def Minkowski_product(x,y) -> torch.Tensor:
    return x[...,0]*y[...,0]-(x[...,1:]*y[...,1:]).sum(dim=-1)
def Minkowski_norm(x) -> torch.Tensor:
    return torch.sqrt(torch.clamp(torch.abs(Minkowski_product(x,x)), min=TINY))
# ---------- Small-angle Helpers ----------
def _sinhc(z: torch.Tensor) -> torch.Tensor:
    """Computes sinh(z)/z numerically stable around 0."""
    eps = _eps(z); z2 = z*z
    y = torch.sinh(z) / z.clamp_min(eps)
    y0 = 1.0 + z2/6.0
    return torch.where(z.abs() < eps, y0, y)

def _sech(x: torch.Tensor) -> torch.Tensor:
    return 1.0 / torch.cosh(x)

# ---------- Conversion to Poincare Ball ----------

def PV_to_Poincare(embedding,K):
    norm_sq = torch.norm(embedding, dim=-1)**2
    beta=1/torch.sqrt(1-K*norm_sq)
    return (np.sqrt(abs(K)) * beta / (1 + beta)).unsqueeze(-1) * embedding
    
def Poincare_to_PV(embedding,K):
    norm_sq = torch.norm(embedding, dim=-1)**2
    gamma=1/torch.sqrt(1+K*norm_sq)
    return 2*(gamma**2).unsqueeze(-1) * embedding
class PV_layer_norm(nn.Module):

    def __init__(self, k: float, dimension: int):
        super().__init__()
        self.k = float(k)
        self.neg_k = -self.k                    # -K (positive value, equivalent to c)
        self.s = 1.0 / math.sqrt(self.neg_k) 
        self.eucnorm = nn.LayerNorm(dimension)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
    
        return _pv_expmap0(self.eucnorm(_pv_logmap0(x,  self.s, eps= TINY) ),  self.s, eps= TINY)
  
    
# =====================================================================
#                           Proper-Velocity Space
# =====================================================================
class PVManifold:
    """
    PV model defined by curvature K < 0.
    Parameter 'k' must be negative (e.g., -1.0).
    """
    def __init__(self, k: float):
        assert k < 0, f"Curvature K must be negative for PV hyperbolic space, got {k}."
        self.k = float(k)
        self.neg_k = -self.k                    # -K (positive value, equivalent to c)
        self.s = 1.0 / math.sqrt(self.neg_k)    # s = 1/sqrt(-K)
        self.sqrt_neg_k = math.sqrt(self.neg_k) # sqrt(-K)
        # Backwards-compat alias: many callers used a positive curvature "c"
        self.c = self.neg_k

    # ----- Compatibility helpers -----
    def _ensure_curvature(self, c: T.Optional[float]) -> None:
        if c is None:
            return
        requested_k = -abs(float(c))
        if not math.isclose(requested_k, self.k, rel_tol=1e-6, abs_tol=1e-8):
            # Keep silent unless mismatch is critical; old code often reuses c inconsistently.
            pass

    # [cite_start]----- Exp/Log at the origin [cite: 3521-3522] -----
    def expmap0(self, v: torch.Tensor, c: T.Optional[float] = None) -> torch.Tensor:
        self._ensure_curvature(c)
        return _pv_expmap0(v, self.s, _eps(v))

    # Backwards compatibility alias
    def exp0(self, v: torch.Tensor, c: T.Optional[float] = None) -> torch.Tensor:
        return self.expmap0(v, c=c)

    def logmap0(self, y: torch.Tensor, c: T.Optional[float] = None) -> torch.Tensor:
        self._ensure_curvature(c)
        return _pv_logmap0(y, self.s, _eps(y))

    def log0(self, y: torch.Tensor, c: T.Optional[float] = None) -> torch.Tensor:
        return self.logmap0(y, c=c)

    def dist0(self, y: torch.Tensor) -> torch.Tensor:
        return _pv_dist0(y, self.s)

    def gyro_scalar_mul(
        self,
        r: float | torch.Tensor,
        x: torch.Tensor,
        zmax: float | None = 50.0,
    ) -> torch.Tensor:
        """
        PV gyro-scalar multiplication: r (x) x
        Formula (Eq 3): 
          r (x) x = (1/sqrt(-K)) * sinh( r * asinh( sqrt(-K)||x|| ) ) * x/||x||
        """
        if not torch.is_tensor(r):
            r = torch.tensor(r, device=x.device, dtype=x.dtype)
        zmax_val = float(zmax) if zmax is not None else -1.0
        return _pv_gyro_scalar_mul(x, r, self.s, _eps(x), zmax_val)

    # [cite_start]----- PV Gyroaddition [cite: 3380] -----
    def gyro_add(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _pv_gyro_add(x, y, self.k, self.neg_k, TINY)

    def gyro_neg(self, x: torch.Tensor) -> torch.Tensor:
        return _pv_gyro_neg(x)
    
    # [cite_start]----- Geodesic Distance [cite: 3514] -----
    def dist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _pv_dist(x, y, self.k, self.neg_k, self.s, TINY)

    # [cite_start]----- Log Map at x (General) [cite: 3512, 5479] -----
    def log_map(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _pv_log_map(x, y, self.k, self.neg_k, self.s, TINY)

    # [cite_start]----- Exp Map at x (General) [cite: 3511] -----
    def exp_map(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return _pv_exp_map(x, v, self.k, self.neg_k, self.sqrt_neg_k, TINY)

    # ----- Project Tangent (Helper) -----
    def proj_tan(self, v: torch.Tensor, max_norm: float = 20.0) -> torch.Tensor:
        return _pv_proj_tan(v, max_norm, _eps(v))

    def proj_tan0(self, v: torch.Tensor, c: T.Optional[float] = None, max_norm: float = 20.0) -> torch.Tensor:
        self._ensure_curvature(c)
        return self.proj_tan(v, max_norm=max_norm)

    def proj(self, x: torch.Tensor, c: T.Optional[float] = None, max_norm: float = 50.0) -> torch.Tensor:
        self._ensure_curvature(c)
        if max_norm is None:
            return x
        return _pv_proj(x, float(max_norm), _eps(x))
    def Lorentz_prod(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _pv_Lorentz_prod(x, y, self.k, TINY)
    def Lorentz_norm(self, x: torch.Tensor):
        return _pv_Lorentz_norm(x, self.k, TINY)
    def geodesic_mid(self, x: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
        return _pv_geodesic_mid(x, y, alpha, self.k, self.neg_k, self.s, TINY)
    
    def Lorentz_midpoint(self, xs: torch.Tensor, weights: torch.Tensor= None) -> torch.Tensor:
        """Lorentz barycenter via ambient sum. Uniform if weights is None, else weighted sum."""
        if weights is None:
            num = xs.sum(dim=-2)
            t_sum=torch.sqrt(torch.clamp((xs*xs).sum(dim=-1)-1/self.k, min=TINY)).sum(dim=-1)
            denom= self.sqrt_neg_k*torch.clamp(Minkowski_norm(torch.cat((t_sum.unsqueeze(-1),num), axis=-1)), min=1e-12)
            return num / denom.unsqueeze(-1)
        else: 
            ts=torch.sqrt(torch.clamp((xs*xs).sum(dim=-1)-1/self.k, min=TINY))
            ys=torch.cat((ts.unsqueeze(-1),xs), axis=-1)
            num= weights @ ys
            denom= self.sqrt_neg_k*torch.clamp(Minkowski_norm(num), min=1e-12)
            return num[..., 1:] / denom.unsqueeze(-1)
            

# =====================================================================
#                  PV Multinomial Logistic Regression
# =====================================================================
class PVManifoldMLR(nn.Module):
    """
    PV MLR layer using curvature K < 0.
    Implements the CORRECTED formula from PVNN (File 2) which uses cosh/sinh.
    
    Parameters per class k:
        z_k: Direction in tangent space at origin
        r_k: Scalar bias (distance along geodesic)
    """
    def __init__(self, k, in_features: int, num_classes: int):
        super().__init__()
        self.k = k
        self.neg_k = -self.k
        self.s = 1.0 / math.sqrt(self.neg_k)
        self.sqrt_neg_k = math.sqrt(self.neg_k)

        self.d = in_features
        self.K_classes = num_classes

        # Parameters defined in tangent space at origin
        self.z = nn.Parameter(torch.empty(self.K_classes, self.d))
        self.r = nn.Parameter(torch.empty(self.K_classes, 1))
        self.reset_parameters()

    def reset_parameters(self):
        # Initialization
        nn.init.uniform_(self.z, a=-1/np.sqrt(self.d), b=1/np.sqrt(self.d))
        nn.init.uniform_(self.r, a=-1/np.sqrt(self.d), b=1/np.sqrt(self.d))
        
        #nn.init.normal_(self.z, mean=0.0, std=1e-2)
        
        #nn.init.normal_(self.r, mean=1, std=0.25)#nn.init.uniform_(self.r, a=-1e-3, b=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, d] (Points in PV space)
        Returns: [B, K_classes] (Logits)
        
        [cite_start]Formula based on PVNN Thm 5.2[cite: 3609]:
        v_k(x) = (||z||/sqrt(-K)) * asinh( ... )
        Argument inside asinh:
           sqrt(-K)/||z|| * [ cosh(sqrt(-K)r) <x,z> - sinh(sqrt(-K)r) * sqrt(1-K||x||^2) * ||z||/sqrt(-K) ]
        """

        # Precompute ||z_k||
        z_norm = self.z.norm(dim=-1, keepdim=True).clamp_min(TINY) # [K, 1]
        
        # 1. Hyperbolic radius term: sr = sqrt(-K) * r_k
        sr = self.sqrt_neg_k * self.r.squeeze(-1) # [K_classes]
        sr = sr.clamp(-15.0, 15.0) # Numerical stability clip
        
        cosh_sr = torch.cosh(sr) # [K]
        sinh_sr = torch.sinh(sr) # [K]
        
        # Term A: cosh(sr) * <x, z>
        xz = x @ self.z.t() # [B, K]
        term_A = cosh_sr.unsqueeze(0) * xz # [B, K]
        
        # 2. Term B involving beta factor
        # beta_x^{-1} = sqrt(1 - K ||x||^2)
        # Note: self.k is negative, so -self.k is positive
        x_sq = (x*x).sum(dim=-1, keepdim=True)
        beta_inv = torch.sqrt(1.0 - self.k * x_sq) # [B, 1]
        
        # [cite_start]From eq[cite: 3609]: term is sinh(sr) * sqrt(1-K||x||^2) * (||z|| / sqrt(-K))
        # Note: The raw formula subtracts: sinh(sr) * beta_inv
        # But we need to account for the normalization factors outside the bracket in the theorem.
        # [cite_start]Let's align strictly with [cite: 3609] structure:
        # v_k = ||z||/c' * asinh( c'/||z|| * <x,z> * cosh - sinh * beta_inv ) ??? 
        # Actually, let's look at the expanded form derived in code context:
        # The subtractive term B needs to match the dimension of A (which is <x,z>).
        # <x,z> has units length^2? No, length. 
        # beta_inv is unitless.
        # So we need a length factor. It comes from ||z||/sqrt(-K).
        
        term_B = (sinh_sr.unsqueeze(0) / self.sqrt_neg_k) * z_norm.t() * beta_inv # [B, K]
        
        # 3. Combine
        # Factor C = sqrt(-K) / ||z||
        factor_C = self.sqrt_neg_k / z_norm.t() # [1, K]
        
        argument = factor_C * (term_A - term_B)
        #argument = torch.clamp(argument, -1e6, 1e6)
        
        # 4. Final Scale: ||z|| / sqrt(-K)
        scale = z_norm.t() / self.sqrt_neg_k
        
        return scale * torch.asinh(argument)





# =====================================================================
#                           PV Fully Connected
# =====================================================================
class PVFC(nn.Module):
    """
    PV Fully Connected Layer using K < 0.
    Maps PV -> PV via hyperplane distances.
    
    y_k = (1/sqrt(-K)) * sinh( sqrt(-K) * act(v_k(x)) )
    """
    def __init__(self, k, in_features: int, out_features: int, 
                 use_bias: bool = True, act: str = 'none'):
        super().__init__()
        self.k=k
        self.neg_k = -self.k                    # -K (positive value, equivalent to c)
        self.s = 1.0 / math.sqrt(self.neg_k)    # s = 1/sqrt(-K)
        self.sqrt_neg_k = math.sqrt(self.neg_k) # sqrt(-K)
        # 1. Linear-like transformation (calculates v_k)
        self.mlr = PVManifoldMLR(k=self.k, in_features=in_features, num_classes=out_features)

        # 2. Bias setup
        self.use_bias = use_bias
        self.bias = nn.Parameter(torch.zeros(out_features)) if use_bias else None
       
        
        # 3. Inner activation (applied to the distance v_k)
        self.act = act.lower() if isinstance(act, str) else 'none'

    def _activate_v(self, v: torch.Tensor) -> torch.Tensor:
        """Apply non-linearity to the signed distances."""
        if self.act== 'gelu':
            return F.gelu(v)
        if self.act == 'relu':
            return F.relu(v)
        if self.act == 'tanh':
            return torch.tanh(v)
        if self.act == 'softplus':
            return F.softplus(v, beta=1, threshold=20.)
        return v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Get signed distances v_k(x) [B, out]
        
        s = 1/self.sqrt_neg_k
        v = self.mlr(x) 
        
        # 2. Apply optional inner activation on distances
        v = self._activate_v(v)
        
        # 3. Apply non-linearity to map distance back to coordinate
        # y = (1/sqrt(-K)) * sinh( sqrt(-K) * v )
        arg = self.sqrt_neg_k * v
        arg = torch.clamp(arg, -15.0, 15.0) # Numerical stability clip
        y = (1.0 / self.sqrt_neg_k) * torch.sinh(arg)
        
        # 4. Apply Bias (via Gyro-addition in PV space)
        if self.use_bias and self.bias is not None:
            # Bias is a vector in tangent space at origin
            # Map it to manifold: Exp_0(bias)
            b_hyp = _pv_expmap0(self.bias.unsqueeze(0), self.s, _eps(v))
            # Add bias: y (+) b
            y = _pv_gyro_add(y, b_hyp, self.k, self.neg_k, TINY)
            
        return y

class PV_MLP_Classifier(nn.Module):

    def __init__(self, k, num_hidden, dim_hidden, classes, in_features: int):
        super().__init__()
        if isinstance(classes, torch.Tensor):
            self.classes = classes.cpu().numpy()
        else:
            self.classes = np.array(classes)
        if num_hidden is None or num_hidden == 0:
            self.model=PVManifoldMLR(k=k, in_features=in_features, num_classes=len(classes))
        else:
            hidden_layers=[PVFC(k=k, in_features=in_features, out_features=dim_hidden, use_bias=True, act='gelu')]
            for i in range(num_hidden-1):
                hidden_layers.append(PVFC(k=k, in_features=dim_hidden, out_features=dim_hidden, use_bias=True, act='gelu'))
            self.model=nn.Sequential(*hidden_layers, PVManifoldMLR(k=k, in_features=dim_hidden, num_classes=len(classes)))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)

        return logits
    def predict(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
            logits = self.forward(x)
            preds = torch.argmax(logits, dim=1)
            return (torch.tensor(self.classes)[preds.cpu()]).numpy()
        else:
            logits = self.forward(x)
            preds = torch.argmax(logits, dim=1)
            return torch.tensor(self.classes)[preds.cpu()]

    
    def train_PV_MLP_Classifier(self, X, y, epochs=100, lr=0.01, batch_size=64, device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")):
        """
        Trains the PVManifoldMLR using precalculated embeddings.
        Accepts string labels by factorizing them and returns a wrapper with a
        sklearn-like `predict` that returns labels in the original form.

        Args:
            X: np.array or torch.Tensor of shape [N, embedding_dim]
            y: np.array or torch.Tensor of shape [N] (integer or string labels)
            num_classes: Total unique cell types (if None, inferred from y)
            k: Curvature (must be negative)
        """
        # 1. Prepare Data
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)

        # Work on a numpy view of y to detect string/object dtypes
        if isinstance(y, torch.Tensor):
            y_arr = y.cpu().numpy()
        else:
            y_arr = np.array(y)

        # Detect string/object labels and factorize
        sorter=np.argsort(self.classes)
        y_indices = sorter[np.searchsorted(self.classes, y_arr, sorter=sorter)]
        identity=np.eye(len(self.classes))
        y_vec=identity[y_indices]
        y_tensor = torch.tensor(y_vec, dtype=torch.float32)
        dataset = TensorDataset(X, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # 2. Initialize Layer
        self.model.to(device)
        
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        # 3. Training Loop
        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0
            
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                
                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                
                loss.backward()
                # Gradient clipping is highly recommended for hyperbolic layers
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
            #     epoch_loss += loss.item()
            #     _, predicted = logits.max(1)
            #     total += batch_y.size(0)
            #     correct += predicted.eq(batch_y).sum().item()

            # if (epoch + 1) % 10 == 0 or epoch == 0:
            #     acc = 100. * correct / total
            #     print(f"Epoch {epoch+1:3d}: Loss = {epoch_loss/len(loader):.4f}, Acc = {acc:.2f}%")
    def predict(self,X: torch.Tensor):
        """Predict class labels using a PVManifoldMLR model.

        This mirrors sklearn.linear_model.LogisticRegression.predict:
        - computes scores via the PVManifoldMLR forward pass
        - returns the class with maximum score per sample

        Args:
            model: trained PVManifoldMLR model
            X: input tensor of shape [n_samples, n_features]
            classes: optional array-like of class labels corresponding to model outputs

        Returns:
            Tensor of predicted class indices or class labels.
        """
        if not isinstance(X, torch.Tensor):
            X = torch.as_tensor(X, dtype=torch.float32)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        X = X.to(device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
        return self.classes[preds]


class PVFC_2(nn.Module):
    """
    PV Fully Connected Layer using K < 0.
    Maps PV -> PV via hyperplane distances.
    
    y_k = (1/sqrt(-K)) * sinh( sqrt(-K) * act(v_k(x)) )
    """
    def __init__(self, k, in_features: int, out_features: int, 
                 use_bias: bool = True, act: str = 'none'):
        super().__init__()
        self.in_feat=in_features
        self.out_feat=out_features
        self.k=k
        self.neg_k = -self.k                    # -K (positive value, equivalent to c)
        self.s = 1.0 / math.sqrt(self.neg_k)    # s = 1/sqrt(-K)
        self.sqrt_neg_k = math.sqrt(self.neg_k) # sqrt(-K)
        # 1. Linear-like transformation (calculates v_k)
        # 2. Bias setup
        self.use_bias = use_bias
        self.bias = nn.Parameter(torch.zeros(out_features)) if use_bias else None
        self.linear=nn.Linear(in_features=in_features, out_features=out_features, bias=True)

        # 3. Inner activation (applied to the distance v_k)
        self.act = act.lower() if isinstance(act, str) else 'none'
        self.reset_parameters()
    def reset_parameters(self):
        nn.init.normal_(self.linear.weight, mean=0, std=1/np.sqrt(self.out_feat))
        nn.init.uniform_(self.linear.bias, a=-1/np.sqrt(self.out_feat), b=1/np.sqrt(self.out_feat))
        
        
    # def _activate(self, v: torch.Tensor) -> torch.Tensor:
    #     """Apply non-linearity to the signed distances."""
    #     if self.act== 'gelu':
    #         return _pv_expmap0(F.gelu(_pv_logmap0(v,self.s, _eps(v))),self.s, _eps(v))
    #     if self.act == 'relu':
    #         return  _pv_expmap0(F.relu(_pv_logmap0(v,self.s, _eps(v))),self.s, _eps(v))
    #     if self.act == 'tanh':
    #         return  _pv_expmap0(torch.tanh(_pv_logmap0(v,self.s, _eps(v))),self.s, _eps(v))
    #     if self.act == 'softplus':
    #         return  _pv_expmap0(F.softplus(_pv_logmap0(v,self.s, _eps(v)), beta=1, threshold=20.),self.s, _eps(v))
    #     return v
    def _activate_v(self, v: torch.Tensor) -> torch.Tensor:
            """Apply non-linearity to the signed distances."""
            if self.act== 'gelu':
                return F.gelu(v)
            if self.act == 'relu':
                return F.relu(v)
            if self.act == 'tanh':
                return torch.tanh(v)
            if self.act == 'softplus':
                return F.softplus(v, beta=1, threshold=20.)
            return v
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x=_pv_logmap0(x,self.s, _eps(x))
        x=_pv_expmap0(self._activate_v(self.linear(x)),self.s, _eps(x))
        if self.use_bias:
            x=_pv_gyro_add(x, self.bias.unsqueeze(0), self.k, self.neg_k, TINY)
        
            
        return x

class PVMLR_2(nn.Module):
    """
    PV Fully Connected Layer using K < 0.
    Maps PV -> PV via hyperplane distances.
    
    y_k = (1/sqrt(-K)) * sinh( sqrt(-K) * act(v_k(x)) )
    """
    def __init__(self, k, in_features: int, num_classes: int):
        super().__init__()
        self.in_feat=in_features
        self.k=k
        self.neg_k = -self.k                    # -K (positive value, equivalent to c)
        self.s = 1.0 / math.sqrt(self.neg_k)    # s = 1/sqrt(-K)
        self.sqrt_neg_k = math.sqrt(self.neg_k) # sqrt(-K)
        # 1. Linear-like transformation (calculates v_k)
        # 2. Bias setup
        self.linear=nn.Linear(in_features=in_features, out_features=num_classes, bias=True)
        self.reset_paramters()
    def reset_paramters(self):
        nn.init.normal_(self.linear.weight, mean=0, std=1/np.sqrt(self.in_feat))
        nn.init.uniform_(self.linear.bias, a=-1/np.sqrt(self.in_feat), b=1/np.sqrt(self.in_feat))
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x=_pv_logmap0(x,self.s, _eps(x))
        x=self.linear(x)
        
            
        return x

class PVBatchNormTrafo(nn.Module):

    def __init__(self, k: float , N: int, dim: int , momentum: float=0.1, normalize_variance: bool=False, clamp_scale: bool= True):
        super().__init__()
        self.k=k
        self.dim=dim
        self.manifold=PVManifold(k=k)
        self.momentum=momentum
        self.normalize_variance=normalize_variance
        self.clamp_scale=clamp_scale 
        self.beta=nn.Parameter(torch.zeros(dim))
        self.gamma=nn.Parameter(torch.ones(1))
        self.register_buffer('running_mean', torch.zeros((N,dim)))
        self.register_buffer('running_var', torch.ones(N))

    def forward(self,x,node_mask=None):
        B, N, _= x.shape
        if N > self.running_mean.shape[0]:
            raise ValueError(
                f"Sequence length {N} exceeds the configured maximum "
                f"{self.running_mean.shape[0]}."
            )
        running_mean = self.running_mean[:N]
        running_var = self.running_var[:N]

        x=x.permute(1,0,2) #[N, B, d]
        weights = (
            node_mask.transpose(0, 1).to(device=x.device, dtype=x.dtype)
            if node_mask is not None
            else None
        )
       
        # if self.training:
        #     # Fréchet mean approximation via Lorentz midpoint
        #     mean= self.manifold.Lorentz_midpoint(x) #[N,d]

        #     if self.normalize_variance:
        #         var = (self.manifold.dist(x, mean.unsqueeze(1)) ** 2).mean(dim=-1) # [N]
        #         div_factor = torch.sqrt(var + TINY)     #[N]
        #     else:
        #         var = None
        #         div_factor = 1.0
        #     centered_x=self.manifold.gyro_add((self.manifold.gyro_neg(mean)).unsqueeze(1), x) #[N,B,d]
        #     scale = self.gamma.unsqueeze(0) / div_factor #[1,1]
        #     if self.clamp_scale and self.normalize_variance:
        #         scale = torch.clamp(scale, min=0.5, max=2.0)
        #     scaled_x = self.manifold.gyro_scalar_mul(scale.unsqueeze(1), centered_x)
        #    
        if self.training:
            mean = (
                self.manifold.Lorentz_midpoint(x, weights=weights.unsqueeze(1)).squeeze(1)
                if weights is not None
                else self.manifold.Lorentz_midpoint(x)
            )  # [N, dim]

            centered_x = self.manifold.gyro_add(
                self.manifold.gyro_neg(mean).unsqueeze(1),
                x
            )  # [N, B, dim]

            if self.normalize_variance:
                dist_sq = self.manifold.dist(
                    x, mean.unsqueeze(1)
                ).pow(2).squeeze(-1) # [N, B]
                
                if weights is None:
                    var = dist_sq.mean(dim=1)  # [N]
                else:
                    var = (dist_sq * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
                
                div_factor = torch.sqrt(var + TINY)  # [N]
            else:
                var = None
                div_factor = torch.ones(
                    N, device=x.device, dtype=x.dtype
                )

            scale = self.gamma / div_factor  # [N]

            if self.clamp_scale and self.normalize_variance:
                scale = torch.clamp(scale, min=0.5, max=2.0)

            scaled_x = self.manifold.gyro_scalar_mul(
                scale.view(N, 1, 1),
                centered_x
            )
            with torch.no_grad():
                
                self.running_mean[:N].copy_(
                    self.manifold.geodesic_mid(running_mean, mean.detach(), alpha=self.momentum)
                )
                if self.normalize_variance and var is not None:
                    self.running_var[:N].copy_(
                        (1.0 - self.momentum) * running_var
                        + self.momentum * var.detach()
                    )



        else:
            
            centered_x=self.manifold.gyro_add((self.manifold.gyro_neg(running_mean)).unsqueeze(1), x) #[N,B,d]
        
            div_factor = (
                torch.sqrt(running_var + TINY)
                if self.normalize_variance
                else torch.ones(
                    N, device=x.device, dtype=x.dtype
                )
            )

            scale = self.gamma / div_factor  # [N]

            if self.clamp_scale and self.normalize_variance:
                scale = torch.clamp(scale, min=0.5, max=2.0)

            scaled_x = self.manifold.gyro_scalar_mul(
                scale.view(N, 1, 1),
                centered_x
            )
        final_x=self.manifold.gyro_add((self.beta.unsqueeze(0)).unsqueeze(0),scaled_x)
        return final_x.permute(1,0,2)                  


class PVBatchNorm(nn.Module):

    def __init__(self, k: float ,  dim: int , momentum: float=0.1, normalize_variance: bool=False, clamp_scale: bool= True):
        super().__init__()
        self.k=k
        self.dim=dim
        self.manifold=PVManifold(k=k)
        self.momentum=momentum
        self.normalize_variance=normalize_variance
        self.clamp_scale=clamp_scale 
        self.beta=nn.Parameter(torch.zeros(dim))
        self.gamma=nn.Parameter(torch.tensor(1.0))
        self.register_buffer('running_mean', torch.zeros(dim))
        self.register_buffer('running_var', torch.tensor(1.0))

    def forward(self,x):
       
        if self.training:
            # Fréchet mean approximation via Lorentz midpoint
            mean= self.manifold.Lorentz_midpoint(x) #[d]

            if self.normalize_variance:
                var = ((self.manifold.dist(x, mean.unsqueeze(0)) ** 2).squeeze(-1)).mean() # 
                div_factor = torch.sqrt(var + TINY)     #
            else:
                var = None
                div_factor = 1.0
            centered_x=self.manifold.gyro_add((self.manifold.gyro_neg(mean)).unsqueeze(0), x) #[B,d]
            scale = self.gamma.unsqueeze(0)/ div_factor #[1,1]
            if self.clamp_scale and self.normalize_variance:
                scale = torch.clamp(scale, min=0.5, max=2.0)
            scaled_x = self.manifold.gyro_scalar_mul(scale, centered_x)
            with torch.no_grad():
               
                self.running_mean.copy_(
                    self.manifold.geodesic_mid(self.running_mean, mean.detach(), alpha=self.momentum)
                )
                if self.normalize_variance and var is not None:
                    self.running_var.copy_(
                        (1.0 - self.momentum) * self.running_var
                        + self.momentum * var.detach()
                    )
        else:
            centered_x=self.manifold.gyro_add((self.manifold.gyro_neg(self.running_mean)).unsqueeze(0), x) #[B,d]

            div_factor = (
                torch.sqrt(self.running_var + TINY)
                if self.normalize_variance else 1.0
            )
            scale = self.gamma.unsqueeze(0) / div_factor
            if self.clamp_scale and self.normalize_variance:
                scale = torch.clamp(scale, min=0.5, max=2.0)
            scaled_x = self.manifold.gyro_scalar_mul(scale, centered_x)

        final_x=self.manifold.gyro_add(self.beta.unsqueeze(0),scaled_x)

        return final_x

def init_two_gaussians(weight, mean=1, std=0.1, p=0.5):
    with torch.no_grad():
        mask = torch.rand_like(weight) < p

        weight[mask] = -mean + std * torch.randn_like(weight[mask])
        weight[~mask] = mean + std * torch.randn_like(weight[~mask])

def frechet_mean(points, k):
    
    space = Hyperboloid(dim=points.shape[-1])

    # X has shape (n_samples, 3) and lies on the
    # radius-r hyperboloid.
    points_unit = points *np.sqrt(-k)
    time_coords=np.sqrt(1+np.diagonal(points_unit @points_unit.transpose(-1,-2), axis1=-1, axis2=-2))
    points_hyperboloid=np.append(np.expand_dims(time_coords,-1), points_unit, axis=-1)
    estimator = FrechetMean(space=space, method="adaptive")
    estimator.fit(points_hyperboloid)

    fr_mean =  estimator.estimate_/np.sqrt(-k)
    return fr_mean