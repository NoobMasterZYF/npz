"""
读取 saved_dataset.npz 文件并展示所有数据的结构和统计信息。

用法:
    python read_npz.py
    python read_npz.py --path F:/saved_dataset.npz
"""

import argparse
import numpy as np
import os


def print_separator(title: str = ""):
    """打印分隔线"""
    if title:
        print(f"\n{'=' * 70}")
        print(f"  {title}")
        print(f"{'=' * 70}")
    else:
        print(f"{'-' * 70}")


def analyze_array(name: str, arr: np.ndarray):
    """分析单个数组并打印统计信息"""
    print_separator(f"Key: '{name}'")
    print(f"  Shape:        {arr.shape}")
    print(f"  Dtype:        {arr.dtype}")
    print(f"  Total 元素数:   {arr.size:,}")
    print(f"  ���存大小:    {arr.nbytes / 1024 / 1024:.2f} MB")

    # 如果是结构化/字符串类型，特殊处理
    if arr.dtype.kind == 'U':  # Unicode 字符串
        print(f"  前 5 个值:     {arr[:5]}")
        print(f"  后 5 个值:     {arr[-5:]}")
        return

    if arr.dtype.kind == 'S':  # 字节字符串
        print(f"  前 5 个值:     {arr[:5]}")
        return

    # 数值类型
    print(f"  Min:          {arr.min():.6f}")
    print(f"  Max:          {arr.max():.6f}")
    print(f"  Mean:         {arr.mean():.6f}")
    print(f"  Std:          {arr.std():.6f}")

    # 检查是否有 NaN / Inf
    nan_count = np.isnan(arr).sum()
    inf_count = np.isinf(arr).sum()
    if nan_count > 0:
        print(f"  ⚠ NaN 数量:    {nan_count:,}")
    if inf_count > 0:
        print(f"  ⚠ Inf 数量:    {inf_count:,}")

    # 展示前几个维度的样本值
    if arr.ndim == 1:
        print(f"  前 10 个值:    {arr[:10]}")
    elif arr.ndim == 2:
        print(f"  第一行前 10 列: {arr[0, :10]}")
    elif arr.ndim == 3:
        # 3D: 用 [0, 0, :10] 展示
        print(f"  位置 [0,0,:10]: {arr[0, 0, :10]}")
    elif arr.ndim >= 4:
        # 4D+: 展平前10个
        print(f"  前 10 个值:    {arr.ravel()[:10]}")


def explore_npz(filepath: str):
    """读取并探索 npz 文件"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")

    file_size_mb = os.path.getsize(filepath) / 1024 / 1024 / 1024
    print_separator(f"NPZ 文件: {filepath}")
    print(f"  文件大小:     {file_size_mb:.2f} GB")

    # 加载 npz
    print(f"\n  正在加载文件 (大文件可能需要一些时间)...")
    data = np.load(filepath, allow_pickle=True)
    keys = list(data.keys())

    print(f"  加载完成！数据集包含 {len(keys)} 个键: {keys}")

    # 逐个分析
    for key in keys:
        analyze_array(key, data[key])

    # 总结
    print_separator("总结")
    print(f"  数据集包含 {len(keys)} 个数组")
    # 推断样本数
    n_samples = data[keys[0]].shape[0] if keys else 0
    print(f"  推断样本数 (第0维): {n_samples}")

    data.close()
    print(f"\n✓ 分析完成！\n")


def main():
    parser = argparse.ArgumentParser(
        description="读取并分析 saved_dataset.npz 文件"
    )
    parser.add_argument(
        "--path",
        type=str,
        default="F:/saved_dataset.npz",
        help="npz 文件路径 (默认: F:/saved_dataset.npz)",
    )
    args = parser.parse_args()
    explore_npz(args.path)


if __name__ == "__main__":
    main()
