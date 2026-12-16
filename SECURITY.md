# 安全策略

本项目是面向稀疏 MoE 路由机制研究的科研代码库。以下是安全漏洞的披露与处理流程。

## 1. 受支持的版本

| 版本 | 支持状态 |
|------|----------|
| 0.1.0 (main) | ✅ 接收安全修复 |

## 2. 漏洞披露

**不要在公开 GitHub Issue、Pull Request 或任何公开论坛中披露安全漏洞。**

请通过以下方式私下联系维护者：

- 邮件：security@sysml-org.org（如已配置）
- 或通过 GitHub 的「Report a vulnerability」私密披露功能

在披露时请尽可能提供：

1. 漏洞标题与简要描述
2. 复现步骤（包括依赖版本、Python 版本、操作系统）
3. 受影响的代码路径与行号
4. 潜在影响评估（数据泄露、代码执行、结果篡改等）
5. 可能的修复建议（可选）

## 3. 处理流程

1. 收到报告后 5 个工作日内确认收悉。
2. 维护者在 30 个工作日内完成初步评估与修复验证。
3. 修复后在 `main` 分支发布补丁提交，并通过 GitHub Release 注明安全修复。
4. 若漏洞涉及依赖包（如 torch、numpy、ruff 等），将同步更新 `requirements-lock.txt` 并通过 `make freeze` 重新生成。

## 4. 依赖漏洞扫描

本项目使用 [`pip-audit`](https://pypi.org/project/pip-audit/) 扫描已知漏洞：

```bash
pip install -e ".[dev]"
pip-audit -r requirements-lock.txt
```

`pip-audit` 已列入 `dev` 可选依赖与 `requirements-lock.txt`，建议在每次依赖升级后运行。

## 5. 科研数据与结果安全

- 实验运行产出（`runs/`）默认不入库（见 `.gitignore`），避免意外提交训练数据或检查点。
- 预注册文件、数据清单中的 SHA-256 指纹应妥善保管，不得上传到公开代码仓库中的明文配置。
- 测试集访问账本（`test_access_ledger.jsonl`）记录测试集解封凭钥，归档时应单独妥善保管。

## 6. 引用

如在安全相关研究中引用本项目，请使用 [`CITATION.cff`](CITATION.cff)。
