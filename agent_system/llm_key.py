# -*- coding: utf-8 -*-
"""llm_key.py — 运行时获取 LLM 密钥（**密钥本身不写入任何文件**）

## 查找顺序
    ① 环境变量 LLM_API_KEY
    ② E:\\密钥\\ 下名称以 sk- 开头的目录（目录名即密钥）
    ③ ~/.dsh_llm_key 文件（单行）

## 安全约定
    · 本模块只返回密钥字符串，**不打印、不落盘、不写日志**
    · 对外只暴露 `mask()`，用于日志里显示前 6 位与长度
    · 任何调用方都不得把密钥写进日志、报告、npz、README 或提交记录
"""
from __future__ import annotations

import os
from typing import Optional

#: 密钥目录（用户指定；目录名即密钥）
KEY_DIR = r'E:\密钥'
#: 密钥前缀
KEY_PREFIX = 'sk-'
#: 备用的用户级文件
USER_KEY_FILE = os.path.join(os.path.expanduser('~'), '.dsh_llm_key')

_cached: Optional[str] = None


def find_key() -> Optional[str]:
    """按约定顺序查找密钥；找不到返回 None。"""
    global _cached
    if _cached:
        return _cached

    # ① 环境变量
    v = os.environ.get('LLM_API_KEY')
    if v and v.strip():
        _cached = v.strip()
        return _cached

    # ② E:\密钥\ 下的 sk- 目录
    try:
        if os.path.isdir(KEY_DIR):
            for name in sorted(os.listdir(KEY_DIR)):
                full = os.path.join(KEY_DIR, name)
                if name.startswith(KEY_PREFIX) and len(name) > 20:
                    _cached = name
                    return _cached
    except OSError:
        pass

    # ③ 用户级文件
    try:
        if os.path.isfile(USER_KEY_FILE):
            with open(USER_KEY_FILE, encoding='utf-8') as f:
                s = f.read().strip()
            if s:
                _cached = s
                return _cached
    except OSError:
        pass
    return None


def mask(k: Optional[str] = None) -> str:
    """只返回可安全打印的摘要：前 6 位 + 长度。"""
    k = k or find_key()
    if not k:
        return '(未找到密钥)'
    return f'{k[:6]}…（长度 {len(k)}）'


def install_env() -> bool:
    """把找到的密钥写入当前进程的环境变量（供既有代码读取）。"""
    k = find_key()
    if not k:
        return False
    os.environ['LLM_API_KEY'] = k
    return True


if __name__ == '__main__':
    install_env()
    print('  llm_key: ' + mask())
    print('  已写入环境变量 LLM_API_KEY（仅当前进程）')
