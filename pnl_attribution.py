"""
PnL归因分析模块
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime


class PnLAttribution:
    """PnL归因分析类"""
    
    def __init__(self, pnl_history: List[Dict], hedge_history: List[Dict] = None):
        """
        初始化PnL归因分析
        
        参数:
            pnl_history: 盈亏历史记录
            hedge_history: 对冲历史记录
        """
        self.pnl_history = pnl_history
        self.hedge_history = hedge_history if hedge_history else []
    
    def calculate_total_pnl(self) -> Dict:
        """
        计算总盈亏
        
        返回:
            总盈亏字典
        """
        if not self.pnl_history:
            return {
                'total_pnl': 0.0,
                'delta_pnl': 0.0,
                'gamma_pnl': 0.0,
                'theta_pnl': 0.0,
                'transaction_cost': 0.0,
                'net_pnl': 0.0
            }
        
        total_delta_pnl = sum(record['delta_pnl'] for record in self.pnl_history)
        total_gamma_pnl = sum(record['gamma_pnl'] for record in self.pnl_history)
        total_theta_pnl = sum(record['theta_pnl'] for record in self.pnl_history)
        
        total_pnl = total_delta_pnl + total_gamma_pnl + total_theta_pnl
        
        transaction_cost = sum(record['transaction_cost'] for record in self.hedge_history)
        net_pnl = total_pnl - transaction_cost
        
        return {
            'total_pnl': total_pnl,
            'delta_pnl': total_delta_pnl,
            'gamma_pnl': total_gamma_pnl,
            'theta_pnl': total_theta_pnl,
            'transaction_cost': transaction_cost,
            'net_pnl': net_pnl
        }
    
    def get_pnl_breakdown(self) -> pd.DataFrame:
        """
        获取PnL分解DataFrame
        
        返回:
            PnL分解DataFrame
        """
        if not self.pnl_history:
            return pd.DataFrame()
        
        data = []
        for i, record in enumerate(self.pnl_history):
            data.append({
                'Time': i,
                'Delta PnL': record['delta_pnl'],
                'Gamma PnL': record['gamma_pnl'],
                'Theta PnL': record['theta_pnl'],
                'Total PnL': record['total_pnl'],
                'Price': record['current_price'],
                'Net Delta': record['net_delta']
            })
        
        return pd.DataFrame(data)
    
    def get_cumulative_pnl(self) -> pd.DataFrame:
        """
        获取累积PnL
        
        返回:
            累积PnL DataFrame
        """
        pnl_df = self.get_pnl_breakdown()
        
        if pnl_df.empty:
            return pd.DataFrame()
        
        cumulative_df = pnl_df.copy()
        cumulative_df['Cumulative Delta PnL'] = cumulative_df['Delta PnL'].cumsum()
        cumulative_df['Cumulative Gamma PnL'] = cumulative_df['Gamma PnL'].cumsum()
        cumulative_df['Cumulative Theta PnL'] = cumulative_df['Theta PnL'].cumsum()
        cumulative_df['Cumulative Total PnL'] = cumulative_df['Total PnL'].cumsum()
        
        return cumulative_df
    
    def get_pnl_contribution(self) -> Dict:
        """
        获取PnL贡献度
        
        返回:
            PnL贡献度字典
        """
        total_pnl = self.calculate_total_pnl()
        
        if total_pnl['total_pnl'] == 0:
            return {
                'delta_contribution': 0.0,
                'gamma_contribution': 0.0,
                'theta_contribution': 0.0,
                'transaction_cost_contribution': 0.0
            }
        
        delta_contribution = (total_pnl['delta_pnl'] / total_pnl['total_pnl']) * 100
        gamma_contribution = (total_pnl['gamma_pnl'] / total_pnl['total_pnl']) * 100
        theta_contribution = (total_pnl['theta_pnl'] / total_pnl['total_pnl']) * 100
        transaction_cost_contribution = (total_pnl['transaction_cost'] / total_pnl['total_pnl']) * 100
        
        return {
            'delta_contribution': delta_contribution,
            'gamma_contribution': gamma_contribution,
            'theta_contribution': theta_contribution,
            'transaction_cost_contribution': transaction_cost_contribution
        }
    
    def get_risk_metrics(self) -> Dict:
        """
        获取风险指标
        
        返回:
            风险指标字典
        """
        if not self.pnl_history:
            return {}
        
        pnl_series = [record['total_pnl'] for record in self.pnl_history]
        
        # 波动率
        volatility = np.std(pnl_series)
        
        # 最大回撤
        cumulative_pnl = np.cumsum(pnl_series)
        max_drawdown = np.max(np.maximum.accumulate(cumulative_pnl) - cumulative_pnl)
        
        # 夏普比率
        sharpe_ratio = np.mean(pnl_series) / volatility if volatility > 0 else 0
        
        # 胜率
        winning_trades = sum(1 for pnl in pnl_series if pnl > 0)
        win_rate = winning_trades / len(pnl_series)
        
        # 盈亏比
        winning_pnl = sum(pnl for pnl in pnl_series if pnl > 0)
        losing_pnl = sum(abs(pnl) for pnl in pnl_series if pnl < 0)
        profit_loss_ratio = winning_pnl / losing_pnl if losing_pnl > 0 else 0
        
        return {
            'volatility': volatility,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'total_trades': len(pnl_series)
        }
    
    def generate_report(self) -> str:
        """
        生成PnL归因报告
        
        返回:
            报告文本
        """
        total_pnl = self.calculate_total_pnl()
        contribution = self.get_pnl_contribution()
        risk_metrics = self.get_risk_metrics()
        
        report = "=" * 80 + "\n"
        report += "PnL归因分析报告\n"
        report += "=" * 80 + "\n\n"
        
        report += "【总盈亏】\n"
        report += f"  总PnL: ${total_pnl['total_pnl']:,.2f}\n"
        report += f"  净PnL: ${total_pnl['net_pnl']:,.2f}\n"
        report += f"  交易成本: ${total_pnl['transaction_cost']:,.2f}\n\n"
        
        report += "【PnL分解】\n"
        report += f"  Delta PnL: ${total_pnl['delta_pnl']:,.2f} ({contribution['delta_contribution']:.2f}%)\n"
        report += f"    └─ 说明: Delta PnL是绝对金额，不是百分比。大于100是正常的。\n"
        report += f"    └─ 公式: Delta PnL = 净Delta × 价格变化量\n"
        report += f"    └─ 示例: 持有100手期权(Delta=0.5)，价格变化$3 → Delta PnL = 50 × $3 = $150\n"
        report += f"  Gamma PnL: ${total_pnl['gamma_pnl']:,.2f} ({contribution['gamma_contribution']:.2f}%)\n"
        report += f"  Theta PnL: ${total_pnl['theta_pnl']:,.2f} ({contribution['theta_contribution']:.2f}%)\n\n"
        
        report += "【风险指标】\n"
        report += f"  波动率: {risk_metrics.get('volatility', 0):,.2f}\n"
        report += f"  最大回撤: ${risk_metrics.get('max_drawdown', 0):,.2f}\n"
        report += f"  夏普比率: {risk_metrics.get('sharpe_ratio', 0):,.2f}\n"
        report += f"  胜率: {risk_metrics.get('win_rate', 0):,.2%}\n"
        report += f"  盈亏比: {risk_metrics.get('profit_loss_ratio', 0):,.2f}\n"
        report += f"  总交易次数: {risk_metrics.get('total_trades', 0)}\n"
        report += f"  对冲次数: {len(self.hedge_history)}\n\n"
        
        report += "【策略评估】\n"
        
        # 策略评估
        if total_pnl['net_pnl'] > 0:
            report += "  ✓ 策略盈利\n"
        else:
            report += "  ✗ 策略亏损\n"
        
        if contribution['gamma_contribution'] > 0:
            report += "  ✓ Gamma收益为正（波动收益）\n"
        else:
            report += "  ✗ Gamma收益为负（波动损失）\n"
        
        if contribution['theta_contribution'] > 0:
            report += "  ✓ Theta收益为正（时间价值收益）\n"
        else:
            report += "  ✗ Theta收益为负（时间价值衰减）\n"
        
        if risk_metrics.get('sharpe_ratio', 0) > 1:
            report += "  ✓ 夏普比率良好\n"
        else:
            report += "  ✗ 夏普比率偏低\n"
        
        report += "\n" + "=" * 80 + "\n"
        
        return report
    
    def plot_pnl_attribution(self) -> go.Figure:
        """
        绘制PnL归因图
        
        返回:
            Plotly图表对象
        """
        cumulative_df = self.get_cumulative_pnl()
        
        if cumulative_df.empty:
            return go.Figure()
        
        fig = go.Figure()
        
        # 添加累积PnL曲线
        fig.add_trace(go.Scatter(
            x=cumulative_df['Time'],
            y=cumulative_df['Cumulative Total PnL'],
            mode='lines',
            name='累积总PnL',
            line=dict(color='black', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=cumulative_df['Time'],
            y=cumulative_df['Cumulative Delta PnL'],
            mode='lines',
            name='累积Delta PnL',
            line=dict(color='blue', width=1, dash='dash')
        ))
        
        fig.add_trace(go.Scatter(
            x=cumulative_df['Time'],
            y=cumulative_df['Cumulative Gamma PnL'],
            mode='lines',
            name='累积Gamma PnL',
            line=dict(color='green', width=1, dash='dash')
        ))
        
        fig.add_trace(go.Scatter(
            x=cumulative_df['Time'],
            y=cumulative_df['Cumulative Theta PnL'],
            mode='lines',
            name='累积Theta PnL',
            line=dict(color='red', width=1, dash='dash')
        ))
        
        fig.update_layout(
            title='PnL归因分析',
            xaxis_title='时间',
            yaxis_title='累积PnL ($)',
            hovermode='x unified',
            template='plotly_white'
        )
        
        return fig
    
    def plot_pnl_breakdown(self) -> go.Figure:
        """
        绘制PnL分解柱状图
        
        返回:
            Plotly图表对象
        """
        total_pnl = self.calculate_total_pnl()
        
        labels = ['Delta PnL', 'Gamma PnL', 'Theta PnL', '交易成本']
        values = [
            total_pnl['delta_pnl'],
            total_pnl['gamma_pnl'],
            total_pnl['theta_pnl'],
            -total_pnl['transaction_cost']
        ]
        
        # 根据正负值设置颜色
        colors = []
        for value in values:
            if value >= 0:
                colors.append('#2ecc71')  # 绿色表示正收益
            else:
                colors.append('#e74c3c')  # 红色表示负收益
        
        fig = go.Figure(data=[go.Bar(
            x=labels,
            y=values,
            marker=dict(color=colors),
            text=[f'${v:,.2f}' for v in values],
            textposition='outside'
        )])
        
        # 添加零线
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        
        fig.update_layout(
            title='PnL分解',
            xaxis_title='PnL类型',
            yaxis_title='金额 ($)',
            template='plotly_white',
            showlegend=False
        )
        
        return fig
    
    def plot_hedge_timeline(self) -> go.Figure:
        """
        绘制对冲时间线
        
        返回:
            Plotly图表对象
        """
        if not self.hedge_history:
            return go.Figure()
        
        times = [i for i in range(len(self.hedge_history))]
        hedge_quantities = [record['hedge_quantity'] for record in self.hedge_history]
        prices = [record['price'] for record in self.hedge_history]
        
        fig = go.Figure()
        
        # 添加对冲数量柱状图
        fig.add_trace(go.Bar(
            x=times,
            y=hedge_quantities,
            name='对冲数量',
            marker_color='blue'
        ))
        
        # 添加价格线
        fig.add_trace(go.Scatter(
            x=times,
            y=prices,
            mode='lines+markers',
            name='价格',
            yaxis='y2',
            line=dict(color='red', width=2)
        ))
        
        fig.update_layout(
            title='对冲操作时间线',
            xaxis_title='对冲次数',
            yaxis_title='对冲数量',
            yaxis2=dict(
                title='价格',
                overlaying='y',
                side='right'
            ),
            template='plotly_white',
            barmode='group'
        )
        
        return fig
    
    def export_to_csv(self, filename: str):
        """
        导出数据到CSV
        
        参数:
            filename: 文件名
        """
        pnl_df = self.get_pnl_breakdown()
        cumulative_df = self.get_cumulative_pnl()
        
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            pnl_df.to_excel(writer, sheet_name='PnL Breakdown', index=False)
            cumulative_df.to_excel(writer, sheet_name='Cumulative PnL', index=False)
            
            if self.hedge_history:
                hedge_df = pd.DataFrame(self.hedge_history)
                hedge_df.to_excel(writer, sheet_name='Hedge History', index=False)
