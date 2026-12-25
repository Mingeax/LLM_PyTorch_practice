GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,  # 模型中Tf块的数量
    "drop_rate": 0.1,
    "qkv_bias": False,  # 是否在多头注意力线性层中添加一个偏置向量,用于查询,键和值的计算
}
