"""
数据获取模块 - 支持yfinance和akshare两种数据源
"""

import yfinance as yf
import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, Optional
import config
import time
from functools import wraps
import os

# 设置代理环境变量（如果配置中启用代理）
if config.USE_PROXY:
    os.environ['HTTP_PROXY'] = config.HTTP_PROXY
    os.environ['HTTPS_PROXY'] = config.HTTPS_PROXY
    print(f"已启用代理: {config.HTTP_PROXY}")


def retry_on_rate_limit(max_retries: int = 3, delay: float = 2.0):
    """
    重试装饰器，用于处理API请求频率限制
    
    参数:
        max_retries: 最大重试次数
        delay: 重试之间的延迟（秒）
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    error_msg = str(e).lower()
                    
                    # 检查是否是频率限制错误
                    if 'rate limit' in error_msg or 'too many requests' in error_msg:
                        if attempt < max_retries - 1:
                            wait_time = delay * (attempt + 1)
                            print(f"遇到API频率限制，等待 {wait_time:.1f} 秒后重试... (尝试 {attempt + 1}/{max_retries})")
                            time.sleep(wait_time)
                        continue
                    else:
                        # 其他错误直接抛出
                        raise
            
            # 所有重试都失败后抛出最后一个异常
            raise last_exception
        return wrapper
    return decorator


class DataFetcher:
    """市场数据获取器 - 支持yfinance和akshare两种数据源"""
    
    def __init__(self, symbol: str = config.DEFAULT_SYMBOL, data_source: str = None):
        """
        初始化数据获取器
        
        参数:
            symbol: 股票代码
            data_source: 数据源 ('yfinance' 或 'akshare')，如果为None则使用配置中的默认值
        """
        self.symbol = symbol
        self.data_source = data_source if data_source else config.DATA_SOURCE
        # 缓存akshare的实时数据，用于查找股票交易所信息
        self._akshare_spot_data = None
        print(f"使用数据源: {self.data_source}")
    
    def _get_exchange_prefix(self, symbol: str) -> str:
        """
        获取股票代码对应的交易所前缀
        
        参数:
            symbol: 股票代码（如 'AAPL', 'MSFT'）
        
        返回:
            交易所前缀 ('105', '106', '107')
        """
        # 常见股票代码到交易所的映射
        # 105: 纳斯达克（NASDAQ）
        # 106: 纽约证券交易所（NYSE）
        # 107: 美国证券交易所（AMEX）
        common_stocks = {
            # 纳斯达克（NASDAQ）- 105
            'AAPL': '105',  # 苹果
            'MSFT': '105',  # 微软
            'GOOGL': '105', # 谷歌
            'GOOG': '105',  # 谷歌A类
            'AMZN': '105',  # 亚马逊
            'TSLA': '105',  # 特斯拉
            'META': '105',  # Meta
            'NVDA': '105',  # 英伟达
            'NFLX': '105',  # Netflix
            'ADBE': '105',  # Adobe
            'CSCO': '105',  # 思科
            'INTC': '105',  # 英特尔
            'PYPL': '105',  # PayPal
            'EBAY': '105',  # eBay
            'JD': '105',    # 京东（中概股）
            'BIDU': '105',  # 百度（中概股）
            
            # 纽约证券交易所（NYSE）- 106
            'BABA': '106',  # 阿里巴巴（中概股）
            'PDD': '106',   # 拼多多（中概股）
            'NTES': '106',  # 网易（中概股）
            'TCEHY': '106', # 腾讯ADR
            'JPM': '106',   # 摩根大通
            'BAC': '106',   # 美国银行
            'WMT': '106',   # 沃尔玛
            'DIS': '106',   # 迪士尼
            'KO': '106',    # 可口可乐
            'PEP': '106',   # 百事可乐
            'IBM': '106',   # IBM
            'GE': '106',    # 通用电气
        }
        
        # 首先检查常见股票映射
        if symbol in common_stocks:
            return common_stocks[symbol]
        
        # 如果不在映射中，尝试从akshare实时数据中查找
        try:
            if self._akshare_spot_data is None:
                print("正在获取akshare美股实时数据以确定交易所...")
                self._akshare_spot_data = ak.stock_us_spot_em()
            
            # 查找股票代码
            stock_data = self._akshare_spot_data[self._akshare_spot_data['代码'].str.contains(symbol)]
            
            if not stock_data.empty:
                # 提取前缀
                code = stock_data['代码'].iloc[0]
                prefix = code.split('.')[0]
                print(f"从akshare找到 {symbol} 的交易所前缀: {prefix}")
                return prefix
            
        except Exception as e:
            print(f"从akshare查找交易所信息失败: {e}")
        
        # 如果找不到，默认使用纳斯达克前缀
        print(f"未找到 {symbol} 的交易所信息，使用默认纳斯达克前缀 105")
        return '105'
    
    def _convert_symbol_for_akshare(self, symbol: str) -> str:
        """
        将股票代码转换为akshare格式
        
        参数:
            symbol: yfinance格式的股票代码（如 'AAPL'）
        
        返回:
            akshare格式的股票代码（如 '105.AAPL'）
        """
        # akshare美股代码格式：交易所前缀.股票代码
        # 105: 纳斯达克（NASDAQ）
        # 106: 纽约证券交易所（NYSE）
        # 107: 美国证券交易所（AMEX）
        prefix = self._get_exchange_prefix(symbol)
        return f"{prefix}.{symbol}"
    
    def _convert_symbol_from_akshare(self, symbol: str) -> str:
        """
        将akshare格式的股票代码转换回标准格式
        
        参数:
            symbol: akshare格式的股票代码
        
        返回:
            标准格式的股票代码
        """
        return symbol
    
    @retry_on_rate_limit(max_retries=3, delay=2.0)
    def fetch_historical_data(self, period: str = config.DEFAULT_PERIOD, 
                            interval: str = config.DEFAULT_INTERVAL) -> pd.DataFrame:
        """
        获取历史价格数据
        
        参数:
            period: 时间周期（如 '1y', '6mo', '3mo', '90d'）
            interval: 数据间隔（如 '1d', '1h', '15m'）
        
        返回:
            包含OHLCV数据的DataFrame
        """
        try:
            if self.data_source == 'akshare':
                return self._fetch_historical_data_akshare(period, interval)
            else:
                return self._fetch_historical_data_yfinance(period, interval)
        except Exception as e:
            print(f"获取数据时出错: {e}")
            raise
    
    def _fetch_historical_data_yfinance(self, period: str, interval: str) -> pd.DataFrame:
        """使用yfinance获取历史数据"""
        data = yf.download(self.symbol, period=period, interval=interval, progress=False)
        
        if data.empty:
            raise ValueError(f"无法获取 {self.symbol} 的数据")
        
        # 确保数据格式正确
        data.index = pd.to_datetime(data.index)
        data = data.sort_index()
        
        return data
    
    def _fetch_historical_data_akshare(self, period: str, interval: str) -> pd.DataFrame:
        """使用akshare获取历史数据"""
        try:
            # 将period转换为天数
            period_map = {
                '1y': 365,
                '6mo': 180,
                '3mo': 90,
                '1mo': 30,
                '90d': 90,
                '60d': 60,
                '30d': 30
            }
            days = period_map.get(period, 365)
            
            # akshare获取美股数据
            # 使用stock_us_spot_em获取美股实时数据
            # 使用stock_us_hist获取美股历史数据
            symbol_ak = self._convert_symbol_for_akshare(self.symbol)
            
            # 获取历史数据
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            # akshare的美股历史数据接口
            data = ak.stock_us_hist(
                symbol=symbol_ak,
                period="daily",
                start_date=start_date.strftime('%Y%m%d'),
                end_date=end_date.strftime('%Y%m%d'),
                adjust=""
            )
            
            if data.empty:
                raise ValueError(f"无法获取 {self.symbol} 的数据")
            
            # 重命名列以匹配yfinance格式
            data = data.rename(columns={
                '开盘': 'Open',
                '最高': 'High',
                '最低': 'Low',
                '收盘': 'Close',
                '成交量': 'Volume'
            })
            
            # 删除不需要的列（涨跌幅等百分比列，避免混淆）
            # 我们会自己计算收益率，所以不需要这些列
            columns_to_drop = ['成交额', '振幅', '涨跌幅', '涨跌额', '换手率']
            for col in columns_to_drop:
                if col in data.columns:
                    data = data.drop(col, axis=1)
            
            # 确保数据格式正确
            data.index = pd.to_datetime(data['日期'])
            data = data.drop('日期', axis=1)
            data = data.sort_index()
            
            return data
        
        except Exception as e:
            print(f"akshare获取数据失败: {e}")
            # 如果akshare失败，尝试回退到yfinance
            print("尝试回退到yfinance数据源...")
            return self._fetch_historical_data_yfinance(period, interval)
    
    def calculate_returns(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算收益率
        
        参数:
            data: 价格数据
        
        返回:
            包含收益率的DataFrame
        """
        data = data.copy()
        data['Returns'] = data['Close'].pct_change()
        data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
        return data
    
    def calculate_volatility(self, data: pd.DataFrame, window: int = 20) -> float:
        """
        计算历史波动率
        
        参数:
            data: 价格数据
            window: 计算窗口
        
        返回:
            年化波动率
        """
        if 'Log_Returns' not in data.columns:
            data = self.calculate_returns(data)
        
        # 计算滚动波动率
        rolling_vol = data['Log_Returns'].rolling(window=window).std()
        
        # 年化波动率（假设252个交易日）
        annual_vol = rolling_vol.iloc[-1] * np.sqrt(252)
        
        return annual_vol
    
    @retry_on_rate_limit(max_retries=3, delay=2.0)
    def get_current_price(self) -> float:
        """
        获取当前价格
        
        返回:
            当前价格
        """
        try:
            if self.data_source == 'akshare':
                return self._get_current_price_akshare()
            else:
                return self._get_current_price_yfinance()
        except Exception as e:
            print(f"获取当前价格时出错: {e}")
            raise
    
    def _get_current_price_yfinance(self) -> float:
        """使用yfinance获取当前价格"""
        ticker = yf.Ticker(self.symbol)
        data = ticker.history(period='1d')
        
        if data.empty:
            raise ValueError(f"无法获取 {self.symbol} 的当前价格")
        
        return data['Close'].iloc[-1]
    
    def _get_current_price_akshare(self) -> float:
        """使用akshare获取当前价格"""
        try:
            # 获取美股实时数据（使用缓存）
            symbol_ak = self._convert_symbol_for_akshare(self.symbol)
            
            # 如果缓存为空，则获取实时数据
            if self._akshare_spot_data is None:
                print("正在获取akshare美股实时数据...")
                self._akshare_spot_data = ak.stock_us_spot_em()
            
            # 查找对应股票
            stock_data = self._akshare_spot_data[self._akshare_spot_data['代码'] == symbol_ak]
            
            if stock_data.empty:
                raise ValueError(f"无法在akshare中找到 {self.symbol} 的数据")
            
            # 获取当前价格
            current_price = stock_data['最新价'].iloc[0]
            
            if pd.isna(current_price) or current_price == 0:
                raise ValueError(f"{self.symbol} 的当前价格无效")
            
            return float(current_price)
        
        except Exception as e:
            print(f"akshare获取当前价格失败: {e}")
            # 如果akshare失败，尝试回退到yfinance
            print("尝试回退到yfinance数据源...")
            return self._get_current_price_yfinance()
    
    def get_option_chain(self, expiry_date: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        获取期权链数据
        
        参数:
            expiry_date: 到期日期（可选）
        
        返回:
            (calls, puts) 看涨和看跌期权数据
        """
        try:
            ticker = yf.Ticker(self.symbol)
            
            if expiry_date:
                options = ticker.option_chain(expiry_date)
            else:
                # 获取最近的到期日
                expirations = ticker.options
                if not expirations:
                    raise ValueError(f"没有可用的期权到期日")
                options = ticker.option_chain(expirations[0])
            
            return options.calls, options.puts
        
        except Exception as e:
            print(f"获取期权链时出错: {e}")
            raise
    
    def simulate_price_path(self, current_price: float, volatility: float, 
                           days: int = config.SIMULATION_DAYS, 
                           dt: float = 1/252) -> np.ndarray:
        """
        模拟价格路径（几何布朗运动）
        
        参数:
            current_price: 当前价格
            volatility: 波动率
            days: 模拟天数
            dt: 时间步长（年）
        
        返回:
            模拟的价格路径
        """
        np.random.seed(42)  # 设置随机种子以保证可重复性
        
        n_steps = int(days)
        price_path = np.zeros(n_steps + 1)
        price_path[0] = current_price
        
        # 几何布朗运动
        drift = (config.RISK_FREE_RATE - 0.5 * volatility ** 2) * dt
        diffusion = volatility * np.sqrt(dt)
        
        for i in range(1, n_steps + 1):
            random_shock = np.random.normal(0, 1)
            price_path[i] = price_path[i-1] * np.exp(drift + diffusion * random_shock)
        
        return price_path
    
    @retry_on_rate_limit(max_retries=3, delay=2.0)
    def get_market_data_summary(self, period: str = None) -> dict:
        """
        获取市场数据摘要
        
        参数:
            period: 时间周期（如 '1y', '6mo', '3mo', '1mo'），如果为None则使用默认值
        
        返回:
            包含市场数据的字典
        """
        try:
            current_price = self.get_current_price()
            # 使用传入的period，如果没有则使用默认值
            if period is None:
                period = config.DEFAULT_PERIOD
            historical_data = self.fetch_historical_data(period=period)
            volatility = self.calculate_volatility(historical_data)
            
            return {
                'symbol': self.symbol,
                'current_price': current_price,
                'historical_volatility': volatility,
                'historical_data': historical_data,
                'data_period': len(historical_data),
                'data_start': historical_data.index[0],
                'data_end': historical_data.index[-1],
                'price_change': (current_price - historical_data['Close'].iloc[0]) / historical_data['Close'].iloc[0],
                'data_source': self.data_source
            }
        
        except Exception as e:
            print(f"获取市场数据摘要时出错: {e}")
            raise


def get_available_symbols() -> list:
    """
    获取常用的股票代码列表
    
    返回:
        股票代码列表
    """
    return [
        'AAPL',  # Apple
        'GOOGL', # Google
        'MSFT',  # Microsoft
        'AMZN',  # Amazon
        'TSLA',  # Tesla
        'META',  # Meta
        'NVDA',  # NVIDIA
        'JPM',   # JPMorgan
        'V',     # Visa
        'WMT',   # Walmart
        'DIS',   # Disney
        'NFLX',  # Netflix
        'AMD',   # AMD
        'INTC',  # Intel
        'CSCO',  # Cisco
    ]
