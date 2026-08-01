# 夸克网盘 → CloudBase 全云端部署指南

零代码、不买轻量服务器。你的 Mac 只做中间搬运（下载 → 上传网页 → 删掉），全程占用几分钟。

---

## 整体流程（5 步）

```
夸克网盘下载小说.zip  →  打开网页上传  →  点「开始建库」  →  点「开始生成」  →  删掉本地文件
   (Mac上,临时)           (CloudBase里)    (后台跑几小时)      (即用即爽)        (Mac清爽如初)
```

---

## 第一步：从夸克网盘下载小说

在你的 Mac 上，用夸克网盘客户端或网页版（pan.quark.cn）下载小说压缩包。

- 推荐先**全部打包成一个 zip** 再下载
- 10000 篇小说（纯 txt）一般在 1-5 GB
- 下载到桌面或下载文件夹都行，**马上就会删掉**

---

## 第二步：部署到 CloudBase 云托管

你的 WorkBuddy 已经连了 CloudBase。打开 WorkBuddy，在对话框中输入：

> 帮我把 novel-forge 项目部署到 CloudBase 云托管，容器型，公开访问，环境变量 DEEPSEEK_API_KEY 填 sk-xxx，最小实例数 1，CPU 1 核内存 2G

（把 `sk-xxx` 替换成你的真实 Key）

部署需要几分钟。完成后你会得到一个 URL，形如：
`https://novel-forge-xxxxx.service.tcloudbase.com`

**如果你没有 CloudBase 环境**，还需要让 WorkBuddy 先创建一个。输入：

> 帮我在 CloudBase 创建一个新环境，地域选上海

创建完成后，再执行上面的部署命令。

### 备选：自己用终端部署

```bash
cd ~/WorkBuddy/2026-07-31-11-15-04/novel-forge

# 安装 CloudBase CLI
npm install -g @cloudbase/cli

# 登录
tcb login

# 部署云托管（容器型）
tcb cloudrun deploy -e <你的环境ID> --serviceName novel-forge \
  --path . --type container \
  --cpu 1 --mem 2 --minNum 1 --maxNum 2
```

---

## 第三步：上传小说建库

打开你的 CloudBase 服务 URL，页面顶部会显示「库内 0 篇」。

1. 点击「选择文件」，选你从夸克网盘下载的 zip
2. 点「上传」，等待（根据文件大小，1-5 分钟）
3. 看到「✅ 已解压 xxx 个文件」表示成功
4. 点「开始建库」

建库是 CPU 密集型，10000 篇预计 4-8 小时。进度条会实时更新。**支持断点续传**——即使你关了网页、容器重启了，重新点「开始建库」会自动跳过已完成的。

### ❌ 建完库之后，在你的 Mac 上删掉小说文件

拖进废纸篓 → 清空。夸克网盘上有原件，CloudBase 上已有向量库，本机不再需要了。

---

## 第四步：开始生成

建库完成后刷新页面，顶部显示「库内 N 篇 · M 个风格样本」。

在左侧输入灵感，点击「开始生成」——系统会：

1. DeepSeek 出大纲
2. 情节去重（撞车自动重构）
3. 检索匹配文风的范文
4. 逐段扩写（每段带去重检测）
5. 不通过的段自动重写，最多 3 次

---

## 第五步：日常使用

- 生成一次 6000 字短篇：¥0.1-0.3（DeepSeek API 费）
- 加新小说：网页上传 → 点「开始建库」（增量入库，不重建）
- 改去重强度：在 `.env` 或环境变量里调 `DEDUP_VECTOR_THRESHOLD`

---

## 费用速查

| 项目 | 月费/单次费 |
|---|---|
| CloudBase 云托管（1核2G，最小1实例） | ¥190-280/月 |
| 或：开 minNum=0（无请求时缩容到 0） | ¥20-60/月（如果使用不频繁） |
| CloudBase 静态托管（前端） | 免费额度够用 |
| DeepSeek API（每次生成） | ¥0.1-0.5 |
| 夸克网盘下载 | ¥0 |
| **你的 Mac** | **¥0，零占用** |

> 💡 **省钱建议**：先开 minNum=0（无请求时容器休眠）。虽然第一次请求有几十秒冷启动，但日常使用量小的话月费只要几十块。如果嫌慢再改 minNum=1。

---

## 可选：微调升级

RAG 版跑通后如果嫌文风不够像，在 GPU 实例上跑一次微调：

```bash
# 在 CloudBase 容器里构造数据集（调 DeepSeek）
curl -X POST https://你的URL/api/ingest -d '{}'  # 确保库建好了
python -m train.build_dataset --samples 3000

# 下载 train/style_pairs.json 到本地
# 然后你还需要租一台 GPU 训练（按小时，¥30-80）
# 或者也可以继续用 CloudBase，但训练要单独处理
```

---

## 常见问题

**上传 zip 失败？** 可能是文件太大。方法：在夸克网盘分拆成几个小包（每个 < 500MB），逐一上传。

**建库到一半容器重启了？** 没事，点「开始建库」自动跳过已入库的，从断点继续。

**生成卡住？** 多半 DeepSeek API 余额不足或 Key 填错。在 CloudBase 控制台检查环境变量。

**费用超出预期？** CloudBase 控制台 → 云托管 → 服务设置 → 改 minNum=0。或改 CPU=0.25 核。
