"""
期权定价模型 - Black-Scholes模型和希腊字母计算
"""

import numpy as np
from scipy.stats import norm
from typing import Tuple


class OptionPricing:
    """Black-Scholes期权定价模型"""
    
    @staticmethod
    def d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """计算d1参数"""
        return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    
    @staticmethod
    def d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """计算d2参数"""
        return OptionPricing.d1(S, K, T, r, sigma) - sigma * np.sqrt(T)
    
    @staticmethod
    def call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """计算看涨期权价格"""
        if T <= 0:
            return max(S - K, 0)
        
        d1 = OptionPricing.d1(S, K, T, r, sigma)
        d2 = OptionPricing.d2(S, K, T, r, sigma)
        
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    
    @staticmethod
    def put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """计算看跌期权价格"""
        if T <= 0:
            return max(K - S, 0)
        
        d1 = OptionPricing.d1(S, K, T, r, sigma)
        d2 = OptionPricing.d2(S, K, T, r, sigma)
        
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    
    @staticmethod
    def delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call') -> float:
        """计算Delta"""
        if T <= 0:
            # 期权到期后的Delta计算
            # 看涨期权：内在价值 > 0 时Delta为1，否则为0
            # 看跌期权：内在价值 > 0 时Delta为-1，否则为0
            intrinsic_value = (S - K) if option_type == 'call' else (K - S)
            if intrinsic_value > 0:
                return 1.0 if option_type == 'call' else -1.0
            else:
                return 0.0
        
        d1 = OptionPricing.d1(S, K, T, r, sigma)
        
        if option_type == 'call':
            return norm.cdf(d1)
        else:
            return norm.cdf(d1) - 1
    
    @staticmethod
    def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """计算Gamma"""
        if T <= 0:
            return 0.0
        
        d1 = OptionPricing.d1(S, K, T, r, sigma)
        return norm.pdf(d1) / (S * sigma * np.sqrt(T))
    
    @staticmethod
    def theta(S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call') -> float:
        """计算Theta（每天）"""
        if T <= 0:
            return 0.0
        
        d1 = OptionPricing.d1(S, K, T, r, sigma)
        d2 = OptionPricing.d2(S, K, T, r, sigma)
        
        term1 = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
        term2 = -r * K * np.exp(-r * T) * norm.cdf(d2)
        
        if option_type == 'call':
            return (term1 + term2) / 365  # 转换为每天
        else:
            return (term1 - term2 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
    
    @staticmethod
    def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """计算Vega"""
        if T <= 0:
            return 0.0
        
        d1 = OptionPricing.d1(S, K, T, r, sigma)
        return S * norm.pdf(d1) * np.sqrt(T) / 100  # 除以100转换为1%变化
    
    @staticmethod
    def rho(S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call') -> float:
        """计算Rho"""
        if T <= 0:
            return 0.0
        
        d2 = OptionPricing.d2(S, K, T, r, sigma)
        
        if option_type == 'call':
            return K * T * np.exp(-r * T) * norm.cdf(d2) / 100
        else:
            return -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100
    
    @staticmethod
    def calculate_all_greeks(S: float, K: float, T: float, r: float, sigma: float, 
                           option_type: str = 'call') -> dict:
        """计算所有希腊字母"""
        return {
            'price': OptionPricing.call_price(S, K, T, r, sigma) if option_type == 'call' 
                    else OptionPricing.put_price(S, K, T, r, sigma),
            'delta': OptionPricing.delta(S, K, T, r, sigma, option_type),
            'gamma': OptionPricing.gamma(S, K, T, r, sigma),
            'theta': OptionPricing.theta(S, K, T, r, sigma, option_type),
            'vega': OptionPricing.vega(S, K, T, r, sigma),
            'rho': OptionPricing.rho(S, K, T, r, sigma, option_type)
        }


class OptionPosition:
    """期权持仓类"""
    
    def __init__(self, option_type: str, strike: float, expiry: float, 
                 quantity: int, underlying_price: float, volatility: float, 
                 risk_free_rate: float = 0.05):
        """
        初始化期权持仓
        
        参数:
            option_type: 'call' 或 'put'
            strike: 行权价
            expiry: 到期时间（年）
            quantity: 持仓数量（正数为多头，负数为空头）
            underlying_price: 标的资产价格
            volatility: 波动率
            risk_free_rate: 无风险利率
        """
        self.option_type = option_type
        self.strike = strike
        self.expiry = expiry
        self.quantity = quantity
        self.underlying_price = underlying_price
        self.volatility = volatility
        self.risk_free_rate = risk_free_rate
    
    def get_greeks(self) -> dict:
        """获取持仓的希腊字母"""
        greeks = OptionPricing.calculate_all_greeks(
            self.underlying_price, self.strike, self.expiry,
            self.risk_free_rate, self.volatility, self.option_type
        )
        
        # 乘以持仓数量
        for key in greeks:
            greeks[key] = float(greeks[key] * self.quantity)
        
        return greeks
    
    def update_price(self, new_price: float):
        """更新标的资产价格"""
        self.underlying_price = new_price
    
    def update_expiry(self, time_passed: float):
        """更新到期时间"""
        self.expiry = max(0, self.expiry - time_passed)
    
    def get_value(self) -> float:
        """获取持仓价值"""
        if self.option_type == 'call':
            return OptionPricing.call_price(
                self.underlying_price, self.strike, self.expiry,
                self.risk_free_rate, self.volatility
            ) * self.quantity
        else:
            return OptionPricing.put_price(
                self.underlying_price, self.strike, self.expiry,
                self.risk_free_rate, self.volatility
            ) * self.quantity
