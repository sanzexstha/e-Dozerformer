import os
import numpy as np
import torch
import matplotlib.pyplot as plt

def save_model(epoch, lr, model, model_dir, model_name='pems08', horizon=12):
    if model_dir is None:
        return
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    file_name = os.path.join(model_dir, model_name+str(horizon)+'.bin')
    torch.save(
        {
        'epoch': epoch,
        'lr': lr,
        'model': model.state_dict(),
        }, file_name)
    print('save model in ',file_name)


def load_model(model, model_dir, model_name='pems08', horizon=12):
    if not model_dir:
        return
    file_name = os.path.join(model_dir, model_name+str(horizon)+'.bin') 

    if not os.path.exists(file_name):
        return
    with open(file_name, 'rb') as f:
        checkpoint = torch.load(f, map_location=lambda storage, loc: storage)
        print('This model was trained for {} epochs'.format(checkpoint['epoch']))
        model.load_state_dict(checkpoint['model'])
        epoch = checkpoint['epoch']
        lr = checkpoint['lr']
        print('loaded the model...', file_name, 'now lr:', lr, 'now epoch:', epoch)
    return model, lr, epoch

# No warm up.
# 这样学习率下降的慢，加一个除2的
def adjust_learning_rate(optimizer, epoch, args):
    if args.lradj==1:
        lr_adjust = {epoch: args.learning_rate * (0.95 ** (epoch // 1))}
    elif args.lradj==2:
        lr_adjust = {
            0: 0.0001, 5: 0.0005, 10:0.001, 20: 0.0001, 30: 0.00005, 40: 0.00001
            , 70: 0.000001
        }
    elif args.lradj==3:
        lr_adjust = {2: args.learning_rate * 0.5 ** 1, 4: args.learning_rate * 0.5 ** 2,
                     6: args.learning_rate * 0.5 ** 3, 8: args.learning_rate * 0.5 ** 4,
                     10: args.learning_rate * 0.5 ** 5}
    elif args.lradj==4:
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    # Fixed learning rate
    else:
        lr_adjust = {}

    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))
    else:
        for param_group in optimizer.param_groups:
            lr = param_group['lr']
    return lr

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path+'/'+'checkpoint.pth')
        self.val_loss_min = val_loss

class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

class StandardScaler():
    def __init__(self):
        self.mean = 0.
        self.std = 1.
    
    def fit(self, data):
        self.mean = data.mean(0)
        self.std = data.std(0)

    def transform(self, data):
        mean = torch.from_numpy(self.mean).type_as(data).to(data.device) if torch.is_tensor(data) else self.mean
        std = torch.from_numpy(self.std).type_as(data).to(data.device) if torch.is_tensor(data) else self.std
        return (data - mean) / std

    def inverse_transform(self, data):
        mean = torch.from_numpy(self.mean).type_as(data).to(data.device) if torch.is_tensor(data) else self.mean
        std = torch.from_numpy(self.std).type_as(data).to(data.device) if torch.is_tensor(data) else self.std
        return (data * std) + mean


def visual(true, preds=None, name='./pic/test.pdf'):
    """
    Results visualization
    """
    plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')


def test_draw(tensor):
    import matplotlib.pyplot as plt

    size = tensor.size()
    if len(size) == 3:
        tensor = tensor[0, :, :].detach().cpu().numpy()
    if len(size) == 4:
        tensor = tensor[0, 0, :, :].detach().cpu().numpy()

    plt.figure()
    for i in range(1, 5):
        plt.plot(tensor[-i, :], label='feature -{}'.format(i), linewidth=2)
    plt.legend()
    plt.title('test')
    plt.show()

def string_split(str_for_split):
    str_no_space = str_for_split.replace(' ', '')
    str_split = str_no_space.split(',')
    value_list = [eval(x) for x in str_split]

    return value_list

# def get_statistical(file_path):
#     statistics_data = torch.load(os.path.join(file_path, "mean_std_mini.pt"))
#
#     train_diff_mean = statistics_data['diff_mean']
#     train_diff_std = statistics_data['diff_std']
#     train_min = statistics_data['mini']
#     train_mean = statistics_data['stdn_mean']
#     train_std = statistics_data['stdn_std']
#
#     return train_diff_mean, train_diff_std, train_min, train_mean, train_std

def get_statistical(file_path):

    stats_path = os.path.join(file_path, "mean_std_mini.pt")
    try:
        statistics_data = torch.load(stats_path, map_location='cpu', weights_only=False)
    except TypeError:
        # for older torch versions that don't support weights_only
        statistics_data = torch.load(stats_path, map_location='cpu')

    train_diff_mean = statistics_data['diff_mean']
    train_diff_std = statistics_data['diff_std']
    train_min = statistics_data['mini']
    train_mean = statistics_data['stdn_mean']
    train_std = statistics_data['stdn_std']

    return train_diff_mean, train_diff_std, train_min, train_mean, train_std


def get_statistical_dan(file_path, norm_type):
    stats_path = os.path.join(file_path, "mean_std_mini.pt")
    try:
        statistics_data = torch.load(stats_path, map_location='cpu', weights_only=False)
    except TypeError:
        # for older torch versions that don't support weights_only
        statistics_data = torch.load(stats_path, map_location='cpu')

    if norm_type == 'std':
        train_mean = statistics_data['stdn_mean']
        train_std = statistics_data['stdn_std']
    elif norm_type == 'log-std':
        train_mean = statistics_data['mean']
        train_std = statistics_data['std']

    return train_mean, train_std

from fvcore.nn import FlopCountAnalysis, flop_count_table

# def Cal_FLOPs(model, batch_x, dec_inp, batch_label):
#   # model = model.cuda()
#
#
#   # print(model)
#
#   # inputs = torch.randn(32, 100, 55).cuda()
#
#   flops = FlopCountAnalysis(model, (batch_x, dec_inp, batch_label))
#   # print("unsupported operations: ", unsupported_operations)
#
#   n_param = sum([p.nelement() for p in model.parameters()])
#
#   print(f'FLOPs: {flops.total() / 1e9:.4f} GFLOPs')
#   print("FLOPs by operator:", flops.by_operator())
#
#   print(f'Params:{n_param}')
#   return 0

from thop import profile
import torch
from math import ceil


def count_flops_analytical(model, args):
    """
    Analytical FLOP counter for dozerformer_Linear.

    Standard profilers (THOP, fvcore) cannot count FLOPs for flash attention
    because it uses custom CUDA kernels invisible to Python-level hooks.
    Instead, we compute FLOPs analytically from tensor shapes and mask sparsity.

    Must be called AFTER one forward pass so that _last_nnz is populated
    on each DozerAttention module.

    Returns:
        dict with per-component and total FLOPs
    """
    B = args.batch_size
    seq_len = args.seq_len
    pred_len = args.pred_len
    patch_size = args.patch_size
    embed_dim = args.embed_dim
    n_heads = args.n_heads
    data_dim = args.data_dim
    d_ff = args.d_ff
    encoder_depth = args.encoder_depth

    seg_num = ceil(seq_len / patch_size)
    d_model = embed_dim * patch_size
    d_ff_full = d_ff * patch_size
    d_keys = d_model // n_heads

    # Effective batch size after rearrange: (B * data_dim)
    B_eff = B * data_dim
    L = seg_num  # sequence length at attention level

    results = {}

    # =========================================================================
    # 1. DI_embedding: Conv2d(1, embed_dim, kernel=(3,1), padding='same')
    #    Input: (B, 1, seq_len, data_dim)
    #    FLOPs = 2 * B * embed_dim * seq_len * data_dim * (1 * 3 * 1)
    #    (in_ch=1, kernel_h=3, kernel_w=1)
    # =========================================================================
    embedding_flops = 2 * B * embed_dim * seq_len * data_dim * 3
    results['embedding'] = embedding_flops

    # =========================================================================
    # 2. Encoder layers (x encoder_depth)
    # =========================================================================
    # 2a. Q/K/V/Out projections (4 Linear layers per layer)
    #     Each Linear(d_model, d_model): 2 * B_eff * L * d_model * d_model
    projection_flops_per_layer = 4 * (2 * B_eff * L * d_model * d_model)
    results['projection_per_layer'] = projection_flops_per_layer

    # 2b. Sparse attention FLOPs
    #     Q*K^T: for each active (True) mask entry, we do D multiply-adds = 2*D FLOPs
    #     Attn*V: same
    #     Total: 4 * nnz * D  (nnz already accounts for B_eff, H, L_Q, L_K dims)
    attn_flops_per_layer = 0
    encoder = model.encoder_seasonal.encoder
    for layer_idx, enc_layer in enumerate(encoder.attn_layers):
        inner_attn = enc_layer.attention.inner_attention
        if hasattr(inner_attn, '_last_nnz'):
            nnz = inner_attn._last_nnz
            D = inner_attn._last_D
            layer_attn_flops = 4 * nnz * D
            attn_flops_per_layer += layer_attn_flops
        else:
            # Fallback: dense attention (e.g., ProbAttention, AutoCorrelation, FourierBlock)
            # Dense: nnz = B_eff * H * L * L
            dense_nnz = B_eff * n_heads * L * L
            layer_attn_flops = 4 * dense_nnz * d_keys
            attn_flops_per_layer += layer_attn_flops

    results['attention_total'] = attn_flops_per_layer

    # 2c. FFN per encoder layer
    #     Conv1d(d_model -> d_ff, k=1): 2 * B_eff * L * d_model * d_ff_full
    #     DWConv(d_ff, d_ff, k=3, groups=d_ff): 2 * B_eff * L * d_ff_full * 3
    #     Conv1d(d_ff -> d_model, k=1): 2 * B_eff * L * d_ff_full * d_model
    ffn_flops_per_layer = (
        2 * B_eff * L * d_model * d_ff_full +      # conv1
        2 * B_eff * L * d_ff_full * 3 +             # dwconv (depthwise, k=3)
        2 * B_eff * L * d_ff_full * d_model          # conv2
    )
    results['ffn_per_layer'] = ffn_flops_per_layer

    # 2d. LayerNorm (2 per layer): ~5 * elements each (negligible vs matmuls)
    layernorm_flops_per_layer = 2 * (5 * B_eff * L * d_model)
    results['layernorm_per_layer'] = layernorm_flops_per_layer

    # Total encoder
    encoder_flops = encoder_depth * (
        projection_flops_per_layer +
        ffn_flops_per_layer +
        layernorm_flops_per_layer
    ) + attn_flops_per_layer  # attention already summed across layers
    results['encoder_total'] = encoder_flops

    # =========================================================================
    # 3. Output layers
    #    output_layer_1: Linear(seq_len, pred_len)
    #      Applied on (B, embed_dim, data_dim, seq_len) -> pred_len
    #      FLOPs = 2 * B * embed_dim * data_dim * seq_len * pred_len
    # =========================================================================
    output1_flops = 2 * B * embed_dim * data_dim * seq_len * pred_len
    results['output_layer_1'] = output1_flops

    # output_layer_2: Conv2d(embed_dim, 1, k=(1,1))
    #   Applied on (B, embed_dim, data_dim, pred_len)
    #   FLOPs = 2 * B * 1 * data_dim * pred_len * embed_dim
    output2_flops = 2 * B * data_dim * pred_len * embed_dim
    results['output_layer_2'] = output2_flops

    # =========================================================================
    # 4. Trend model: Linear(seq_len, pred_len)
    #    Applied on (B, data_dim, seq_len) -> pred_len
    #    FLOPs = 2 * B * data_dim * seq_len * pred_len
    # =========================================================================
    trend_flops = 2 * B * data_dim * seq_len * pred_len
    results['trend_model'] = trend_flops

    # =========================================================================
    # 5. RevIN: elementwise ops, negligible
    # =========================================================================
    results['revin'] = 2 * B * seq_len * data_dim * 2  # norm + denorm

    # =========================================================================
    # Total
    # =========================================================================
    total = (
        embedding_flops +
        encoder_flops +
        output1_flops +
        output2_flops +
        trend_flops +
        results['revin']
    )
    results['total'] = total

    # Parameter count
    n_params = sum(p.numel() for p in model.parameters())
    results['params'] = n_params

    # =========================================================================
    # 6. Memory estimation (analytical)
    # =========================================================================
    # Parameter memory: sum of numel * element_size for all params
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    results['param_memory_MB'] = param_bytes / (1024 ** 2)

    # Buffer memory (e.g., pos embeddings registered as buffers, running stats)
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    results['buffer_memory_MB'] = buffer_bytes / (1024 ** 2)

    return results


def count_memory_gpu(model, args, batch_x, batch_x_mark, batch_y_mark, dec_inp, batch_label, batch_cycle):
    """
    Measure actual GPU memory usage during a forward pass using
    torch.cuda CUDA memory tracking.

    Returns dict with memory stats in MB.
    """
    mem = {}

    if not torch.cuda.is_available():
        mem['note'] = 'CUDA not available, skipping GPU memory measurement'
        return mem

    device = next(model.parameters()).device

    # Sync and reset peak stats
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    mem_before = torch.cuda.memory_allocated(device)

    # Forward pass (no grad to mimic inference memory; training adds gradient buffers)
    with torch.no_grad():
        _ = model(batch_x, batch_x_mark, batch_y_mark, dec_inp, batch_label, batch_cycle)

    torch.cuda.synchronize(device)

    mem_after = torch.cuda.memory_allocated(device)
    mem_peak = torch.cuda.max_memory_allocated(device)

    mem['allocated_before_MB'] = mem_before / (1024 ** 2)
    mem['allocated_after_MB'] = mem_after / (1024 ** 2)
    mem['peak_allocated_MB'] = mem_peak / (1024 ** 2)
    mem['activation_memory_MB'] = (mem_peak - mem_before) / (1024 ** 2)

    # Also get reserved (cached) memory from the allocator
    mem['reserved_peak_MB'] = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

    return mem


def count_flops_fvcore(model, batch_x, batch_x_mark, batch_y_mark, dec_inp, batch_label, batch_cycle):
    """
    Count FLOPs using fvcore's FlopCountAnalysis, with a fallback to
    torch.utils.flop_counter.FlopCounterMode if fvcore's JIT tracing fails
    (common with custom CUDA ops or non-tensor inputs).

    NOTE: Both methods hook into standard aten ops (Linear, Conv, matmul, etc.)
    but CANNOT count custom CUDA kernels like flash_sparse_attn_func.
    Use the analytical counter for attention FLOPs.

    Returns dict with results, or error info on failure.
    """
    fvcore_results = {}

    # --- Attempt 1: fvcore FlopCountAnalysis (JIT-trace based) ---
    try:
        inputs = (batch_x, batch_x_mark, batch_y_mark, dec_inp, batch_label, batch_cycle)
        flops = FlopCountAnalysis(model, inputs)
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)

        fvcore_results['fvcore_total_flops'] = flops.total()
        fvcore_results['fvcore_by_operator'] = flops.by_operator()
        fvcore_results['fvcore_by_module'] = flops.by_module()
        fvcore_results['fvcore_table'] = flop_count_table(flops)
        fvcore_results['method'] = 'fvcore'
        return fvcore_results

    except Exception as e:
        fvcore_results['fvcore_trace_error'] = str(e)

    # --- Attempt 2: torch.utils.flop_counter.FlopCounterMode (aten-hook based, no JIT) ---
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad():
            flop_counter = FlopCounterMode(display=False)
            with flop_counter:
                _ = model(batch_x, batch_x_mark, batch_y_mark, dec_inp, batch_label, batch_cycle)

            total_flops = flop_counter.get_total_flops()

        # Extract per-module and per-operator breakdown from get_flop_counts()
        # Returns: Dict[str, Dict[str, int]]  ->  {module_name: {op_name: count}}
        flop_counts = flop_counter.get_flop_counts()
        by_operator = {}
        by_module = {}
        for module_name, op_dict in flop_counts.items():
            module_total = 0
            for op_name, count in op_dict.items():
                op_key = str(op_name)
                by_operator[op_key] = by_operator.get(op_key, 0) + count
                module_total += count
            if module_total > 0:
                by_module[module_name] = module_total

        # Build a table string from by_module
        table_lines = []
        for mod_name, mod_flops in sorted(by_module.items(), key=lambda x: -x[1]):
            table_lines.append(f"    {mod_name:<60s}: {mod_flops:>15,d}  ({mod_flops/1e9:.4f} G)")
        table_str = "\n".join(table_lines) if table_lines else "    (no module breakdown available)"

        fvcore_results['fvcore_total_flops'] = total_flops
        fvcore_results['method'] = 'torch.utils.flop_counter'
        fvcore_results['fvcore_by_operator'] = by_operator
        fvcore_results['fvcore_table'] = table_str

        return fvcore_results

    except ImportError:
        fvcore_results['fvcore_error'] = (
            f"fvcore JIT tracing failed: {fvcore_results.get('fvcore_trace_error', 'unknown')}. "
            f"torch.utils.flop_counter not available (requires PyTorch >= 2.1)."
        )
    except Exception as e2:
        fvcore_results['fvcore_error'] = (
            f"fvcore JIT tracing failed: {fvcore_results.get('fvcore_trace_error', 'unknown')}. "
            f"torch.utils.flop_counter also failed: {e2}"
        )

    return fvcore_results


def print_flops(results, mem_results=None, fvcore_results=None):
    """Pretty-print FLOP breakdown and memory stats."""
    print("\n" + "=" * 60)
    print("  ANALYTICAL FLOP COUNT (dozerformer_Linear)")
    print("=" * 60)
    for key, val in results.items():
        if key == 'params':
            print(f"  {'Parameters':<30s}: {val:>15,d}  ({val/1e6:.2f}M)")
        elif key == 'total':
            print("-" * 60)
            print(f"  {'TOTAL FLOPs':<30s}: {val:>15,d}  ({val/1e9:.4f} GFLOPs)")
        elif key.endswith('_MB'):
            print(f"  {key:<30s}: {val:>15.2f} MB")
        else:
            print(f"  {key:<30s}: {val:>15,d}  ({val/1e9:.4f} GFLOPs)")

    if mem_results:
        print("\n" + "-" * 60)
        print("  GPU MEMORY USAGE (inference forward pass)")
        print("-" * 60)
        for key, val in mem_results.items():
            if key == 'note':
                print(f"  {val}")
            else:
                print(f"  {key:<30s}: {val:>10.2f} MB")

    if fvcore_results:
        method = fvcore_results.get('method', 'unknown')
        print("\n" + "-" * 60)
        print(f"  FLOP COUNT via {method} (standard ops only, misses flash attention)")
        print("-" * 60)
        if 'fvcore_error' in fvcore_results:
            print(f"  Error: {fvcore_results['fvcore_error']}")
        else:
            total_fv = fvcore_results.get('fvcore_total_flops', 0)
            print(f"  {'fvcore_total':<30s}: {total_fv:>15,d}  ({total_fv/1e9:.4f} GFLOPs)")
            #
            # by_op = fvcore_results.get('fvcore_by_operator', {})
            # if by_op:
            #     print("\n  FLOPs by operator:")
            #     for op, count in sorted(by_op.items(), key=lambda x: -x[1]):
            #         print(f"    {op:<40s}: {count:>15,d}  ({count/1e9:.4f} G)")

            # table = fvcore_results.get('fvcore_table', '')
            # if table:
            #     print(f"\n  FLOPs by module (fvcore table):\n{table}")

            # Show delta between analytical and fvcore
            analytical_total = results.get('total', 0)
            if analytical_total and total_fv:
                attn_est = results.get('attention_total', 0)
                print(f"\n  Analytical total:     {analytical_total/1e9:.4f} GFLOPs")
                print(f"  fvcore total:         {total_fv/1e9:.4f} GFLOPs")
                print(f"  Delta (attn estimate): {(analytical_total - total_fv)/1e9:.4f} GFLOPs")
                print(f"  Analytical attn only:  {attn_est/1e9:.4f} GFLOPs")

    print("=" * 60 + "\n")


# Global flag to only count FLOPs once
_flops_counted = False

def Cal_FLOPs(model, batch_x, dec_inp, batch_label):
    """
    Wrapper called from process_one_batch.
    After the first forward pass, computes and prints analytical FLOPs once.
    """
    return 0

# attn_mask: bool tensor, True = attend, False = don't attend
# output attn_bias: same dtype/device as q, with 0 for allowed, big negative for blocked
def mask_to_bias(attn_mask: torch.Tensor, q: torch.Tensor, neg_val: float | None = None):
    attn_mask = attn_mask.to(device=q.device)

    if neg_val is None:
        # safe default for fp16/bf16 kernels (avoid -inf sometimes)
        neg_val = -1e4 if q.dtype == torch.float16 else -1e9

    attn_bias = torch.zeros_like(attn_mask, dtype=q.dtype, device=q.device)
    attn_bias = attn_bias.masked_fill(~attn_mask, neg_val)
    return attn_bias




def process_one_batch(model, batch_x, batch_y, batch_x_mark, batch_y_mark, batch_cycle, batch_label, args):
    global _flops_counted

    batch_x = batch_x.float().to(args.device)
    batch_y = batch_y.float().to(args.device)
    batch_label = batch_label.float().to(args.device)
    batch_cycle = batch_cycle.int().to(args.device)

    # decoder input
    dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
    dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(args.device)

    # encoder - decoder
    if args.use_amp:
        with torch.cuda.amp.autocast():
            if args.output_attention:
                outputs = model(batch_x, batch_x_mark, batch_y_mark, dec_inp, batch_label, batch_cycle)[0]
            else:
                outputs = model(batch_x, batch_x_mark, batch_y_mark, dec_inp, batch_label, batch_cycle)
    else:
        if args.output_attention:
            outputs, attns = model(batch_x, batch_x_mark, batch_y_mark, dec_inp, batch_label, batch_cycle)
        else:
            outputs = model(batch_x, batch_x_mark, batch_y_mark, dec_inp, batch_label, batch_cycle)

        # Count FLOPs and memory once after first forward pass (so _last_nnz is populated)
        if not _flops_counted:
            try:
                flop_results = count_flops_analytical(model, args)
                mem_results = count_memory_gpu(
                    model, args, batch_x, batch_x_mark, batch_y_mark,
                    dec_inp, batch_label, batch_cycle
                )
                fvcore_results = count_flops_fvcore(
                    model, batch_x, batch_x_mark, batch_y_mark,
                    dec_inp, batch_label, batch_cycle
                )
                print_flops(flop_results, mem_results, fvcore_results)
            except Exception as e:
                print(f"[FLOP/Memory counter] Could not compute: {e}")
            _flops_counted = True

        f_dim = -1 if args.features == 'S' else 0

        outputs = outputs[:, -args.pred_len:, f_dim:]
        batch_y = batch_y[:, -args.pred_len:, f_dim:]

    return outputs, batch_y