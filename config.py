"""
配置文件 - 系统参数设置
"""

# 市场参数
RISK_FREE_RATE = 0.05  # 无风险利率
DEFAULT_VOLATILITY = 0.25  # 默认波动率

# 对冲参数
DEFAULT_HEDGE_INTERVAL = 1  # 默认对冲间隔（天）
DEFAULT_DELTA_THRESHOLD = 50  # 默认Delta阈值
TRANSACTION_COST = 0.001  # 交易成本（0.1%）

# 数据参数
DEFAULT_SYMBOL = "AAPL"  # 默认标的
DEFAULT_PERIOD = "1y"  # 默认数据周期
DEFAULT_INTERVAL = "1d"  # 默认数据间隔（改为日数据）
DATA_SOURCE = "yfinance"  # 数据源: 'yfinance' 或 'akshare'

# 模拟参数
SIMULATION_DAYS = 30  # 模拟天数
TRADING_HOURS_PER_DAY = 6.5  # 每天交易小时数

# UI配置
PAGE_TITLE = "自动化做市对冲系统"
PAGE_ICON = "📊"

# 代理配置
USE_PROXY = True  # 是否使用代理
HTTP_PROXY = "http://localhost:7897"  # HTTP代理地址
HTTPS_PROXY = "http://localhost:7897"  # HTTPS代理地址
