import torch
from torch import nn

from ..gpt_dataset import inputsLen
from ..gpt_dataset import sample_embeddings as inputs

# 计算单个输入向量x_2的注意力分数点积
query = inputs[1]
attn_scores_2 = torch.empty(inputsLen)
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)
print("attn_scores_2: ", attn_scores_2)

# 归一化, 获得注意力权重
attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
print("Attention Weights: ", attn_weights_2_tmp)
print("attn_weights_2_tmp.sum(): ", attn_weights_2_tmp.sum())


# 或者, 使用softmax归一化, 手动实现:
def softmax_naive(x):
    return torch.exp(x) / torch.exp(x).sum(dim=0)


attn_weights_2_naive = softmax_naive(attn_scores_2)
print("Attention Weights: ", attn_weights_2_tmp)
print("attn_weights_2_tmp.sum():", attn_weights_2_tmp.sum())

# 更建议使用pytorch封装的实现:
attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
print("Attention Weights: ", attn_weights_2_tmp)
print("attn_weights_2_tmp.sum():", attn_weights_2_tmp.sum())


# 每个嵌入的输入词元x_i和相应的注意力权重相乘得到向量, 再将其求和, 得到上下文向量, 即所有输入向量的加权总和
context_vec_2 = torch.zeros(query.shape)
for i, x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[i] * x_i
print(context_vec_2)

# 循环计算所有输入词元的注意力权重
attn_scores = torch.empty(inputsLen, inputsLen)
for i, x_i in enumerate(inputs):
    for j, x_j in enumerate(inputs):
        attn_scores[i, j] = torch.dot(x_i, x_j)
print("attn_scores1: ", attn_scores)

# 或者用矩阵乘法计算
attn_scores = inputs @ inputs.T
print("attn_scores2: ", attn_scores)

# 归一化
attn_weights = torch.softmax(attn_scores, dim=-1)
print("attn_weights: ", attn_weights)

# 验证每一行总和是否为1
print("All row sums: ", attn_weights.sum(dim=-1))
# 计算所有上下文向量
all_context_vecs = attn_weights @ inputs  # 矩阵相乘
print("all_context_vecs: ", all_context_vecs)

# 实现可训练权重, 即缩放点积注意力
x_2 = inputs[1]  # 第二个输入元素
d_in = inputs.shape[1]  # 输入的嵌入维度为3
d_out = 2  # 输出的嵌入维度为2

torch.manual_seed(123)
# 初始化三个权重矩阵, 用于生成查询向量, 值向量和键向量
W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

# 第二个输入词元的查询向量, 键向量和值向量
query_2 = x_2 @ W_query
key_2 = x_2 @ W_key
value_2 = x_2 @ W_key
print("query_2: ", query_2)

# 用矩阵乘法可以得到所有的键向量和值向量
keys = inputs @ W_key
values = inputs @ W_value
print("keys.shape: ", keys.shape)
print("values.shape: ", values.shape)

keys_2 = keys[1]  # 等于 x_2 @ W_key
# 计算第二个输入词元对自身的注意力分数
attn_score_22 = query_2.dot(keys_2)
print("attn_score_22: ", attn_score_22)

# 计算第二个输入词元对所有输入词元的注意力分数
attn_scores_2 = query_2 @ keys.T
print("attn_scores_2: ", attn_scores_2)

# 将注意力分数缩放(除以键向量嵌入维度的平方根), 并应用softmax归一化得到注意力权重
# 除以维度平方根是为了减小点积, 增加反向传播时的梯度
d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)
print("attn_weights_2: ", attn_weights_2)

# 对值向量进行加权求和, 得到第二个输入词元的上下文向量
# 把注意力权重当作加权因子
context_vec_2 = attn_scores_2 @ values
print("attn_scores_2: ", attn_scores_2)


# 实现一个简化的自注意类
class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
        self.W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
        self.W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

    def forward(self, x):
        queries = x @ self.W_query
        keys = x @ self.W_key
        values = x @ self.W_value
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        context_vec = attn_weights @ values
        return context_vec


# 使用方法
torch.manual_seed(123)
sa_v1 = SelfAttention_v1(d_in, d_out)
print("sa_v1(inputs): ", sa_v1(inputs))


# 使用nn.Linear层进一步优化SelfAttention_v1的实现
class SelfAttention_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        # nn.Linear提供了优化过的权重初始方案
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        context_vec = attn_weights @ values
        return context_vec


# 使用方法同SelfAttention_v1
torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in, d_out)
print(sa_v2(inputs))

# 因果注意力(掩码注意力)
queries = sa_v2.W_query(inputs)
keys = sa_v2.W_key(inputs)
attn_scores = queries @ keys.T
attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)

print("attn_weights:", attn_weights)

context_length = attn_scores.shape[0]
# 获得下三角方阵, 元素为1和0
mask_simple = torch.tril(torch.ones(context_length, context_length))
print("mask_simple: ", mask_simple)

masked_simple = attn_weights * mask_simple
print("masked_simple: ", masked_simple)

# 重新归一化注意力权重
row_nums = masked_simple.sum(dim=-1, keepdim=True)
masked_simple_norm = masked_simple / row_nums
print("masked_simple_norm: ", masked_simple_norm)

# 或者使用优化的掩码方式: 获得上三角方阵, 元素为1和0
mask = torch.triu(
    torch.ones(context_length, context_length), diagonal=1
)  # diagonal是矩阵三角偏移量
masked = attn_scores.masked_fill(mask.bool(), -torch.inf)  # 上三角设为负无穷
print("masked: ", masked)

attn_weights = torch.softmax(masked / keys.shape[-1] ** 0.5, dim=1)
print("attn_weights: ", attn_weights)

# dropout
torch.manual_seed(123)
dropout = torch.nn.Dropout(0.5)  # 50%的dropout率, 即随机丢弃矩阵中一半的元素
example = torch.ones(6, 6)
print("dropout(example):", dropout(example))


# 因果注意力和dropout的注意力类(简化的)
class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)  # 多一个dropout层
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )  # 相当于 self.mask = ..., 不过register_buffer让值可以被 PyTorch 跟踪, 模型改变设备时值会自动跟着移动

    def forward(self, x):
        # 原文为 b, num_tokens, d_in = x.shape
        _b, num_tokens, d_in = x.shape
        print("x.shape, num_tokens, d_in: ", x.shape, num_tokens, d_in)

        keys = self.W_key(x)
        print("keys: ", keys)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        attn_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        return context_vec


# 复制多个输入, 模拟batch
batch = torch.stack((inputs, inputs), dim=0)

# 使用方法类似 SelfAttention_v2:
torch.manual_seed(123)
context_length = batch.shape[1]
ca = CausalAttention(d_in, d_out, context_length, 0.0)
# CausalAttention 继承了 nn.Module, 有 __call__ 方法, 所以其实例可以调用
context_vecs = ca(batch)
print(
    "context_vecs.shape: ", context_vecs.shape
)  # [2,4,2], 第一个2是复制两个输入, 第一个4是输入有四个词元, 第二个2是每个词元是二维嵌入向量(d_out为2)


# 多头注意力类示例
class MultiHeadAttentionWrapper(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        # 生成多个CausalAttention实例
        self.haeds = nn.ModuleList(
            [
                CausalAttention(d_in, d_out, context_length, dropout, qkv_bias)
                for _ in range(num_heads)
            ]
        )

    def forward(self, x):
        # 把每一个CausalAttention实例都调用, 结果拼接成一个大张量
        return torch.cat([head(x) for head in self.haeds], dim=-1)


torch.manual_seed(123)
context_length = batch.shape[1]
d_in, d_out = 3, 2
mha = MultiHeadAttentionWrapper(d_in, d_out, context_length, 0.0, num_heads=3)
context_vecs = mha(batch)

print(context_length)
print("context_vecs.shape:", context_vecs.shape)


# 完整的多头注意力类
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # 使用一个线性层来组合头的输出
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", torch.ones(context_length, context_length, diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # 添加一个num_heads维度来隐式地分隔矩阵, 然后展开最后一个维度

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # 从形状 b,num_tokens,num_heads,head_dim 到 b,num_heads,num_tokens,head_dim
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[
            :num_tokens, :num_tokens
        ]  # 把掩码"裁剪"到与当前输入的 token 数量匹配

        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(
            1, 2
        )  # 形状 b,num_tokens,num_heads,head_dim
        context_vec = context_vec.contiguous().view(
            b, num_tokens, self.d_out
        )  # 组合头, self.d_out形状为self.num_heads*self.head_dim
        context_vec = self.out_proj(context_vec)  # 可选的线性投影

        return context_vec


# 用法同CausalAttention
torch.manual_seed(123)
batch_size, context_length, d_in = batch.shape
d_out = 2
mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)
context_vecs = mha(batch)
print("context_vecs:", context_vecs, "context_vecs.shape:", context_vecs.shape)
