"""
对冲策略核心逻辑
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime
import config
from option_pricing import OptionPosition, OptionPricing


class Portfolio:
    """期权组合类"""
    
    def __init__(self, positions: List[OptionPosition] = None):
        """
        初始化组合
        
        参数:
            positions: 期权持仓列表
        """
        self.positions = positions if positions else []
        self.underlying_position = 0  # 标的资产持仓
    
    def add_position(self, position: OptionPosition):
        """添加持仓"""
        self.positions.append(position)
    
    def remove_position(self, index: int):
        """移除持仓"""
        if 0 <= index < len(self.positions):
            self.positions.pop(index)
    
    def get_options_delta_only(self) -> float:
        """计算期权的净Delta（不包括标的资产持仓）"""
        total_delta = 0.0
        
        for position in self.positions:
            greeks = position.get_greeks()
            total_delta += float(greeks['delta'])
        
        return float(total_delta)
    
    def get_net_delta(self) -> float:
        """计算组合的Net Delta（包括标的资产持仓）"""
        total_delta = self.get_options_delta_only()
        
        # 加上标的资产持仓的Delta（标的的Delta=1）
        total_delta += self.underlying_position
        
        return float(total_delta)
    
    def get_net_gamma(self) -> float:
        """计算组合的Net Gamma"""
        total_gamma = 0.0
        
        for position in self.positions:
            greeks = position.get_greeks()
            total_gamma += float(greeks['gamma'])
        
        return float(total_gamma)
    
    def get_net_theta(self) -> float:
        """计算组合的Net Theta"""
        total_theta = 0.0
        
        for position in self.positions:
            greeks = position.get_greeks()
            total_theta += float(greeks['theta'])
        
        return float(total_theta)
    
    def get_portfolio_value(self) -> float:
        """计算组合总价值"""
        total_value = 0.0
        
        for position in self.positions:
            total_value += float(position.get_value())
        
        return float(total_value)
    
    def update_prices(self, new_price: float):
        """更新所有持仓的标的资产价格"""
        for position in self.positions:
            position.update_price(new_price)
    
    def update_expiry(self, time_passed: float):
        """更新所有持仓的到期时间"""
        for position in self.positions:
            position.update_expiry(time_passed)
    
    def hedge_underlying(self, quantity: float):
        """对冲标的资产"""
        self.underlying_position += quantity
    
    def get_portfolio_summary(self) -> Dict:
        """获取组合摘要"""
        return {
            'net_delta': self.get_net_delta(),
            'net_gamma': self.get_net_gamma(),
            'net_theta': self.get_net_theta(),
            'portfolio_value': self.get_portfolio_value(),
            'underlying_position': self.underlying_position,
            'num_positions': len(self.positions)
        }


class HedgeStrategy:
    """对冲策略类"""
    
    def __init__(self, portfolio: Portfolio, hedge_interval: int = config.DEFAULT_HEDGE_INTERVAL,
                 delta_threshold: float = config.DEFAULT_DELTA_THRESHOLD,
                 transaction_cost: float = config.TRANSACTION_COST):
        """
        初始化对冲策略
        
        参数:
            portfolio: 期权组合
            hedge_interval: 对冲间隔（天）
            delta_threshold: Delta阈值
            transaction_cost: 交易成本
        """
        self.portfolio = portfolio
        self.hedge_interval = hedge_interval
        self.delta_threshold = delta_threshold
        self.transaction_cost = transaction_cost
        
        self.hedge_history = []  # 对冲历史记录
        self.pnl_history = []  # 盈亏历史记录
        self.total_transaction_cost = 0.0  # 总交易成本
    
    def should_hedge(self, current_time: int, last_hedge_time: int, 
                    force: bool = False) -> Tuple[bool, str]:
        """
        判断是否应该对冲
        
        参数:
            current_time: 当前时间
            last_hedge_time: 上次对冲时间
            force: 是否强制对冲
        
        返回:
            (是否对冲, 触发原因)
        """
        if force:
            return True, "强制对冲"
        
        # 时间驱动对冲
        time_elapsed = current_time - last_hedge_time
        if time_elapsed >= self.hedge_interval:
            return True, f"时间驱动（{time_elapsed}秒）"
        
        # 阈值驱动对冲
        net_delta = self.portfolio.get_net_delta()
        if abs(net_delta) >= self.delta_threshold:
            return True, f"阈值驱动（|Delta|={abs(net_delta):.2f}）"
        
        return False, ""
    
    def execute_hedge(self, current_price: float, simulation_time: datetime = None) -> Dict:
        """
        执行对冲操作
        
        参数:
            current_price: 当前价格
            simulation_time: 模拟时间（如果为None则使用当前系统时间）
        
        返回:
            对冲操作详情
        """
        # 只计算期权的净Delta（不包括标的持仓）
        options_delta = self.portfolio.get_options_delta_only()
        
        # 计算需要的标的持仓（使净Delta为0）
        target_underlying_position = -options_delta
        
        # 计算需要调整的数量
        hedge_quantity = target_underlying_position - self.portfolio.underlying_position
        
        # 执行对冲
        self.portfolio.hedge_underlying(hedge_quantity)
        
        # 计算交易成本
        trade_value = abs(hedge_quantity) * current_price
        cost = float(trade_value * self.transaction_cost)
        self.total_transaction_cost += cost
        
        # 记录对冲历史
        hedge_record = {
            'timestamp': simulation_time if simulation_time else datetime.now(),
            'options_delta_before': options_delta,
            'net_delta_before': self.portfolio.get_net_delta(),
            'hedge_quantity': hedge_quantity,
            'price': current_price,
            'transaction_cost': cost,
            'underlying_position_before': self.portfolio.underlying_position - hedge_quantity,
            'underlying_position_after': self.portfolio.underlying_position
        }
        
        self.hedge_history.append(hedge_record)
        
        return hedge_record
    
    def calculate_pnl(self, previous_price: float, current_price: float, 
                     dt: float, simulation_time: datetime = None) -> Dict:
        """
        计算盈亏
        
        参数:
            previous_price: 前一个价格
            current_price: 当前价格
            dt: 时间步长（年）
            simulation_time: 模拟时间（如果为None则使用当前系统时间）
        
        返回:
            盈亏详情
        """
        # 获取组合的希腊字母
        net_delta = self.portfolio.get_net_delta()
        net_gamma = self.portfolio.get_net_gamma()
        net_theta = self.portfolio.get_net_theta()
        
        # 计算价格变化
        dS = current_price - previous_price
        
        # 计算Delta PnL
        delta_pnl = float(net_delta * dS)
        
        # 计算Gamma PnL（二阶项）
        gamma_pnl = float(0.5 * net_gamma * (dS ** 2))
        
        # 计算Theta PnL（时间衰减）
        theta_pnl = float(net_theta * dt * 365)  # 转换为年
        
        # 总PnL
        total_pnl = float(delta_pnl + gamma_pnl + theta_pnl)
        
        # 记录PnL历史
        pnl_record = {
            'timestamp': simulation_time if simulation_time else datetime.now(),
            'previous_price': previous_price,
            'current_price': current_price,
            'dS': dS,
            'net_delta': net_delta,
            'net_gamma': net_gamma,
            'net_theta': net_theta,
            'delta_pnl': delta_pnl,
            'gamma_pnl': gamma_pnl,
            'theta_pnl': theta_pnl,
            'total_pnl': total_pnl
        }
        
        self.pnl_history.append(pnl_record)
        
        return pnl_record
    
    def run_simulation(self, price_path: np.ndarray, dt: float = 1/252, 
                      start_date: datetime = None) -> Dict:
        """
        运行模拟
        
        参数:
            price_path: 价格路径
            dt: 时间步长（年）
            start_date: 模拟起始日期（如果为None则使用当前日期）
        
        返回:
            模拟结果
        """
        self.hedge_history = []
        self.pnl_history = []
        self.total_transaction_cost = 0.0
        
        last_hedge_time = 0
        current_time = 0
        
        # 设置起始日期
        if start_date is None:
            start_date = datetime.now().replace(hour=9, minute=30, second=0, microsecond=0)
        
        for i in range(1, len(price_path)):
            previous_price = price_path[i-1]
            current_price = price_path[i]
            
            # 计算模拟时间（每天按6.5小时交易时间计算）
            days_passed = i * dt * 252  # 转换为交易日
            simulation_time = start_date + pd.Timedelta(days=days_passed)
            
            # 更新组合价格和到期时间
            self.portfolio.update_prices(current_price)
            self.portfolio.update_expiry(dt)
            
            # 计算盈亏
            pnl = self.calculate_pnl(previous_price, current_price, dt, simulation_time)
            
            # 判断是否需要对冲
            should_hedge, reason = self.should_hedge(current_time, last_hedge_time)
            
            if should_hedge:
                hedge = self.execute_hedge(current_price, simulation_time)
                last_hedge_time = current_time
            
            current_time += 1
        
        # 计算总盈亏
        total_pnl = float(sum(record['total_pnl'] for record in self.pnl_history))
        
        # 计算归因PnL
        total_delta_pnl = float(sum(record['delta_pnl'] for record in self.pnl_history))
        total_gamma_pnl = float(sum(record['gamma_pnl'] for record in self.pnl_history))
        total_theta_pnl = float(sum(record['theta_pnl'] for record in self.pnl_history))
        
        # 净PnL（扣除交易成本）
        net_pnl = float(total_pnl - self.total_transaction_cost)
        
        return {
            'total_pnl': total_pnl,
            'net_pnl': net_pnl,
            'delta_pnl': total_delta_pnl,
            'gamma_pnl': total_gamma_pnl,
            'theta_pnl': total_theta_pnl,
            'transaction_cost': float(self.total_transaction_cost),
            'num_hedges': len(self.hedge_history),
            'hedge_history': self.hedge_history,
            'pnl_history': self.pnl_history
        }
    
    def get_performance_metrics(self) -> Dict:
        """
        获取绩效指标
        
        返回:
            绩效指标字典
        """
        if not self.pnl_history:
            return {}
        
        total_pnl = sum(record['total_pnl'] for record in self.pnl_history)
        net_pnl = total_pnl - self.total_transaction_cost
        
        # 计算夏普比率（简化版）
        pnl_series = [record['total_pnl'] for record in self.pnl_history]
        sharpe_ratio = np.mean(pnl_series) / np.std(pnl_series) if np.std(pnl_series) > 0 else 0
        
        # 最大回撤
        cumulative_pnl = np.cumsum(pnl_series)
        max_drawdown = np.max(np.maximum.accumulate(cumulative_pnl) - cumulative_pnl)
        
        # 胜率
        winning_trades = sum(1 for pnl in pnl_series if pnl > 0)
        win_rate = winning_trades / len(pnl_series) if pnl_series else 0
        
        return {
            'total_pnl': total_pnl,
            'net_pnl': net_pnl,
            'transaction_cost': self.total_transaction_cost,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'num_hedges': len(self.hedge_history),
            'num_trades': len(self.pnl_history)
        }
