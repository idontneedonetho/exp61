import torch
from einops import rearrange


def chunk_gated_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    BT: int, #chunk size
):
    # alias
    q, k, v, beta, g = map(lambda x: x.to(torch.float32), [q, k, v, beta, g])
    decay = g
    chunk_size = BT
    b, h, l, d_k = q.shape
    d_v = v.shape[-1]
    q = q * (d_k ** -0.5)
    v = v * beta[..., None]
    k_beta = k * beta[..., None]
    assert l % chunk_size == 0
    # note that diagonal is masked.
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
    q, k, v, k_beta, decay = map(lambda x: rearrange(x, 'b h (n c) d -> b h n c d', c = chunk_size), [q, k, v, k_beta, decay.unsqueeze(-1)])
    decay = decay.squeeze(-1).cumsum(-1)
    mask_strict = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    decay_diff = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).masked_fill(mask_strict, -1e9).clamp(max=0.0)
    L_mask = decay_diff.exp().masked_fill(mask_strict, 0.0)
    eye = torch.eye(chunk_size, dtype=torch.float32, device=q.device)
    L_decay = ((k_beta @ k.transpose(-1, -2)) * L_mask).masked_fill(mask, 0)
    attn_decay = torch.linalg.solve_triangular(eye + L_decay, eye.expand_as(L_decay), upper=False, unitriangular=True)
    k_cumsum = attn_decay @ v
    L_plain = (k_beta @ k.transpose(-1, -2)).masked_fill(mask, 0)
    attn_plain = torch.linalg.solve_triangular(eye + L_plain, eye.expand_as(L_plain), upper=False, unitriangular=True)
    w = k_cumdecay = attn_plain @ k_beta
    u = v = k_cumsum
    S = k.new_zeros(b, h, d_k, d_v)
    o = torch.zeros_like(v)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(0, l // chunk_size):
      q_i, k_i, v_i = q[:, :, i], k[:, :, i], v[:, :, i]
      attn = (q_i @ k_i.transpose(-1, -2) * L_mask[:, :, i]).masked_fill_(mask, 0)
      v_prime = (k_cumdecay[:, :, i] * decay[:, :, i, :, None].exp()) @ S
      v_new = v_i - v_prime
      o_inter = (q_i * decay[:, :, i, :, None].exp()) @ S
      o[:, :, i] = o_inter + attn @ v_new
      S = S * decay[:, :, i, -1, None, None].exp() + (k_i * (decay[:, :, i, -1, None] - decay[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
    return rearrange(o, 'b h n c d -> b h (n c) d'),  rearrange(w, 'b h n c d -> b h (n c) d'),  rearrange(u, 'b h n c d -> b h (n c) d')

def recurrent_gated_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
):
    q, k, v, beta, g = map(lambda x: x.to(torch.float32), [q, k, v, beta, g])
    b, h, l, d_k = q.shape
    d_v = v.shape[-1]
    o = torch.zeros_like(v)
    if initial_state is None:
        state = torch.zeros(b, h, d_k, d_v, device=v.device, dtype=v.dtype)
    else:
        state = initial_state.to(device=v.device, dtype=v.dtype)
    q = q * (d_k ** -0.5)
    for i in range(l):
        _k = k[:, :, i]
        _q = q[:, :, i]
        _v = v[:, :, i].clone()
        state = state.clone() * g[:, :, i].exp()[..., None, None]
        beta_i = beta[:, :, i]
        _v = _v - (state.clone() * _k[..., None]).sum(-2)
        _v = _v * beta_i[..., None]
        state = state.clone() + _k.unsqueeze(-1) * _v.unsqueeze(-2)
        o[:, :, i] = torch.einsum('bhd,bhdm->bhm', _q, state)
    if output_final_state:
        return o, state
    return o
