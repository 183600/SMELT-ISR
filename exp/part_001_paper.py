class SegmentAttentionMask:
    """文档级 segment attention mask（论文 3.1 节）。
    
    输入是每个 token 的文档编号 ``[batch, time]``；注意力只允许
    同一文档内、且 key 位置不晚于 query 位置的 token 可见。
    
    实现有两条路径：
    
    - CUDA：``torch.nn.attention.flex_attention`` 的 BlockMask，
      不物化 [batch, time, time] 的掩码矩阵，能支撑论文的
      batch=256、context=4096 规模；
    - CPU（或 flex_attention 不可用）：物化 bool 掩码，仅用于
      小规模测试与评估；超过 1 GiB 时显式报错，而不是悄悄
      退化成无掩码的因果注意力。
    
    掩码在每次前向构造一次，随后共享给所有 Block（同一 batch
    的所有层/分支使用同一份文档边界）。
    """
    
    def __init__(self, segment_ids: torch.Tensor, memory_limit_bytes: int = 1 << 30):
        """Initialize the SegmentAttentionMask.
        
        Args:
            segment_ids: Tensor of shape [batch, time] containing document IDs
            memory_limit_bytes: Maximum allowed memory for dense mask in bytes (default: 1 GiB)
        """
        # 物化 bool 掩码的内存上限（字节）。B*T*T 超过它时
        # CPU 路径直接报错；论文规模请在 CUDA 上运行。
        self.DENSE_LIMIT_BYTES = memory_limit_bytes