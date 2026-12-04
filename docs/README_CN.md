# E-EnKF 使用说明

1. 安装 Python 3.10 或更高版本，在项目根目录运行 `python -m pip install -r requirements.txt`。
2. 将径流 CSV 文件放入本地 `private_data/` 目录，按 `站点_尺度.csv` 命名，站点、尺度和时间格式见首页 README。数据列为 `date,runoff`，流量单位为 m³/s。
3. 执行 `python main.py --data private_data --out results/run --config config/default.json`。
4. 执行 `python plot_results.py --results results/run --out results/figures` 绘图。

模型参数见 `config/default.json`，每次运行使用新的输出目录。输入数据与计算结果仅保存在本地。
