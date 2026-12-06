#!/bin/bash
echo "=== 开始审查 SMELT-ISR ==="
cd /root/userdata/workspace/SMELT-ISR

# 检查Python代码中的常见问题
echo "检查代码质量..."
python3 -m py_compile $(find . -name "*.py" -not -path "*/\.*" -not -path "*/node_modules/*") 2>&1 | grep -i "error\|warning" || echo "语法检查通过"

# 检查科研方法问题
echo "检查科研方法问题..."
grep -r "import random" --include="*.py" . | head -5
grep -r "np.random" --include="*.py" . | grep -v "seed\|state\|Generator" | head -5

# 检查统计检验是否完整
echo "检查统计检验..."
grep -r "p_value\|pvalue\|significance" --include="*.py" . | head -10

echo "审查完成"
