"""
运行总结和数据分析报告生成器
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from datetime import datetime
import json


class ReportGenerator:
    """报告生成器类"""
    
    def __init__(self, simulation_results: Dict, portfolio_info: Dict = None):
        """
        初始化报告生成器
        
        参数:
            simulation_results: 模拟结果
            portfolio_info: 组合信息
        """
        self.results = simulation_results
        self.portfolio_info = portfolio_info if portfolio_info else {}
    
    def generate_summary(self) -> Dict:
        """
        生成运行总结
        
        返回:
            总结字典
        """
        summary = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_pnl': self.results['total_pnl'],
            'net_pnl': self.results['net_pnl'],
            'delta_pnl': self.results['delta_pnl'],
            'gamma_pnl': self.results['gamma_pnl'],
            'theta_pnl': self.results['theta_pnl'],
            'transaction_cost': self.results['transaction_cost'],
            'num_hedges': self.results['num_hedges'],
            'num_trades': len(self.results['pnl_history']),
            'portfolio_info': self.portfolio_info
        }
        
        return summary
    
    def generate_detailed_analysis(self) -> Dict:
        """
        生成详细分析
        
        返回:
            详细分析字典
        """
        pnl_history = self.results['pnl_history']
        hedge_history = self.results['hedge_history']
        
        # PnL统计
        pnl_series = [record['total_pnl'] for record in pnl_history]
        
        analysis = {
            'pnl_statistics': {
                'mean': np.mean(pnl_series),
                'std': np.std(pnl_series),
                'min': np.min(pnl_series),
                'max': np.max(pnl_series),
                'median': np.median(pnl_series),
                'skewness': self._calculate_skewness(pnl_series),
                'kurtosis': self._calculate_kurtosis(pnl_series)
            },
            'hedge_analysis': self._analyze_hedges(hedge_history),
            'performance_metrics': self._calculate_performance_metrics(pnl_series),
            'risk_analysis': self._analyze_risk(pnl_series),
            'attribution_analysis': self._analyze_attribution()
        }
        
        return analysis
    
    def _calculate_skewness(self, data: List[float]) -> float:
        """计算偏度"""
        if len(data) < 3:
            return 0.0
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return np.mean(((data - mean) / std) ** 3)
    
    def _calculate_kurtosis(self, data: List[float]) -> float:
        """计算峰度"""
        if len(data) < 4:
            return 0.0
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return np.mean(((data - mean) / std) ** 4) - 3
    
    def _analyze_hedges(self, hedge_history: List[Dict]) -> Dict:
        """分析对冲操作"""
        if not hedge_history:
            return {}
        
        hedge_quantities = [record['hedge_quantity'] for record in hedge_history]
        hedge_costs = [record['transaction_cost'] for record in hedge_history]
        
        return {
            'total_hedge_quantity': sum(abs(q) for q in hedge_quantities),
            'avg_hedge_size': np.mean([abs(q) for q in hedge_quantities]),
            'max_hedge_size': max([abs(q) for q in hedge_quantities]),
            'min_hedge_size': min([abs(q) for q in hedge_quantities]),
            'total_hedge_cost': sum(hedge_costs),
            'avg_hedge_cost': np.mean(hedge_costs),
            'hedge_frequency': len(hedge_history) / len(self.results['pnl_history'])
        }
    
    def _calculate_performance_metrics(self, pnl_series: List[float]) -> Dict:
        """计算绩效指标"""
        if not pnl_series:
            return {}
        
        # 累积PnL
        cumulative_pnl = np.cumsum(pnl_series)
        
        # 夏普比率
        sharpe_ratio = np.mean(pnl_series) / np.std(pnl_series) if np.std(pnl_series) > 0 else 0
        
        # 索提诺比率
        downside_returns = [r for r in pnl_series if r < 0]
        downside_std = np.std(downside_returns) if downside_returns else 1
        sortino_ratio = np.mean(pnl_series) / downside_std if downside_std > 0 else 0
        
        # 卡尔马比率
        max_drawdown = np.max(np.maximum.accumulate(cumulative_pnl) - cumulative_pnl)
        calmar_ratio = cumulative_pnl[-1] / max_drawdown if max_drawdown > 0 else 0
        
        # 胜率
        winning_trades = sum(1 for pnl in pnl_series if pnl > 0)
        win_rate = winning_trades / len(pnl_series)
        
        # 盈亏比
        winning_pnl = sum(pnl for pnl in pnl_series if pnl > 0)
        losing_pnl = sum(abs(pnl) for pnl in pnl_series if pnl < 0)
        profit_loss_ratio = winning_pnl / losing_pnl if losing_pnl > 0 else 0
        
        return {
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'max_drawdown': max_drawdown,
            'final_pnl': cumulative_pnl[-1]
        }
    
    def _analyze_risk(self, pnl_series: List[float]) -> Dict:
        """分析风险"""
        if not pnl_series:
            return {}
        
        cumulative_pnl = np.cumsum(pnl_series)
        
        # VaR（95%置信水平）
        var_95 = np.percentile(pnl_series, 5)
        
        # CVaR（条件VaR）
        cvar_95 = np.mean([pnl for pnl in pnl_series if pnl <= var_95])
        
        # 最大连续亏损
        max_consecutive_losses = self._calculate_max_consecutive_losses(pnl_series)
        
        return {
            'var_95': var_95,
            'cvar_95': cvar_95,
            'volatility': np.std(pnl_series),
            'max_consecutive_losses': max_consecutive_losses,
            'downside_deviation': np.std([r for r in pnl_series if r < 0])
        }
    
    def _calculate_max_consecutive_losses(self, pnl_series: List[float]) -> int:
        """计算最大连续亏损次数"""
        max_losses = 0
        current_losses = 0
        
        for pnl in pnl_series:
            if pnl < 0:
                current_losses += 1
                max_losses = max(max_losses, current_losses)
            else:
                current_losses = 0
        
        return max_losses
    
    def _analyze_attribution(self) -> Dict:
        """分析归因"""
        total_pnl = self.results['total_pnl']
        
        if total_pnl == 0:
            return {}
        
        return {
            'delta_contribution': (self.results['delta_pnl'] / total_pnl) * 100,
            'gamma_contribution': (self.results['gamma_pnl'] / total_pnl) * 100,
            'theta_contribution': (self.results['theta_pnl'] / total_pnl) * 100,
            'cost_contribution': (self.results['transaction_cost'] / total_pnl) * 100
        }
    
    def generate_markdown_report(self) -> str:
        """
        生成Markdown格式报告
        
        返回:
            Markdown报告字符串
        """
        summary = self.generate_summary()
        analysis = self.generate_detailed_analysis()
        
        report = f"""# 自动化做市对冲系统 - 运行报告

## 📊 执行摘要

**生成时间**: {summary['timestamp']}

### 关键指标
- **总PnL**: ${summary['total_pnl']:,.2f}
- **净PnL**: ${summary['net_pnl']:,.2f}
- **交易成本**: ${summary['transaction_cost']:,.2f}
- **对冲次数**: {summary['num_hedges']}
- **交易次数**: {summary['num_trades']}

### PnL分解
- **Delta PnL**: ${summary['delta_pnl']:,.2f}
- **Gamma PnL**: ${summary['gamma_pnl']:,.2f}
- **Theta PnL**: ${summary['theta_pnl']:,.2f}

---

## 📈 详细分析

### PnL统计
- **均值**: ${analysis['pnl_statistics']['mean']:,.2f}
- **标准差**: ${analysis['pnl_statistics']['std']:,.2f}
- **最小值**: ${analysis['pnl_statistics']['min']:,.2f}
- **最大值**: ${analysis['pnl_statistics']['max']:,.2f}
- **中位数**: ${analysis['pnl_statistics']['median']:,.2f}
- **偏度**: {analysis['pnl_statistics']['skewness']:.4f}
- **峰度**: {analysis['pnl_statistics']['kurtosis']:.4f}

### 绩效指标
- **夏普比率**: {analysis['performance_metrics']['sharpe_ratio']:.4f}
- **索提诺比率**: {analysis['performance_metrics']['sortino_ratio']:.4f}
- **卡尔马比率**: {analysis['performance_metrics']['calmar_ratio']:.4f}
- **胜率**: {analysis['performance_metrics']['win_rate']:.2%}
- **盈亏比**: {analysis['performance_metrics']['profit_loss_ratio']:.2f}
- **最大回撤**: ${analysis['performance_metrics']['max_drawdown']:,.2f}
- **最终PnL**: ${analysis['performance_metrics']['final_pnl']:,.2f}

### 风险分析
- **VaR (95%)**: ${analysis['risk_analysis']['var_95']:,.2f}
- **CVaR (95%)**: ${analysis['risk_analysis']['cvar_95']:,.2f}
- **波动率**: ${analysis['risk_analysis']['volatility']:,.2f}
- **最大连续亏损**: {analysis['risk_analysis']['max_consecutive_losses']}次
- **下行偏差**: ${analysis['risk_analysis']['downside_deviation']:,.2f}

### 对冲分析
- **总对冲数量**: {analysis['hedge_analysis']['total_hedge_quantity']:.2f}
- **平均对冲规模**: {analysis['hedge_analysis']['avg_hedge_size']:.2f}
- **最大对冲规模**: {analysis['hedge_analysis']['max_hedge_size']:.2f}
- **最小对冲规模**: {analysis['hedge_analysis']['min_hedge_size']:.2f}
- **对冲频率**: {analysis['hedge_analysis']['hedge_frequency']:.2%}

### 归因分析
- **Delta贡献**: {analysis['attribution_analysis']['delta_contribution']:.2f}%
- **Gamma贡献**: {analysis['attribution_analysis']['gamma_contribution']:.2f}%
- **Theta贡献**: {analysis['attribution_analysis']['theta_contribution']:.2f}%
- **成本贡献**: {analysis['attribution_analysis']['cost_contribution']:.2f}%

---

## 💡 策略评估

### 优势
"""
        
        # 添加策略评估
        if analysis['performance_metrics']['sharpe_ratio'] > 1:
            report += "- ✓ 夏普比率良好，风险调整后收益优秀\n"
        else:
            report += "- ✗ 夏普比率偏低，需要优化风险收益比\n"
        
        if analysis['performance_metrics']['win_rate'] > 0.5:
            report += "- ✓ 胜率超过50%，策略具有正期望\n"
        else:
            report += "- ✗ 胜率偏低，需要调整策略参数\n"
        
        if analysis['attribution_analysis']['gamma_contribution'] > 0:
            report += "- ✓ Gamma收益为正，成功捕获波动收益\n"
        else:
            report += "- ✗ Gamma收益为负，需要优化对冲频率\n"
        
        report += "\n### 改进建议\n"
        
        if analysis['hedge_analysis']['total_hedge_cost'] > summary['total_pnl'] * 0.1:
            report += "- 交易成本过高，建议降低对冲频率或优化对冲阈值\n"
        
        if analysis['performance_metrics']['max_drawdown'] > abs(summary['total_pnl']) * 0.5:
            report += "- 最大回撤较大，建议加强风险控制\n"
        
        if analysis['performance_metrics']['sharpe_ratio'] < 0.5:
            report += "- 夏普比率偏低，建议优化策略参数或增加风险管理措施\n"
        
        report += "\n---\n\n*本报告由自动化做市对冲系统自动生成*"
        
        return report
    
    def export_to_json(self, filename: str):
        """
        导出为JSON格式
        
        参数:
            filename: 文件名
        """
        summary = self.generate_summary()
        analysis = self.generate_detailed_analysis()
        
        data = {
            'summary': summary,
            'analysis': analysis,
            'pnl_history': self.results['pnl_history'],
            'hedge_history': self.results['hedge_history']
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    
    def export_to_excel(self, filename: str):
        """
        导出为Excel格式
        
        参数:
            filename: 文件名
        """
        summary = self.generate_summary()
        analysis = self.generate_detailed_analysis()
        
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # 摘要
            pd.DataFrame([summary]).to_excel(
                writer, sheet_name='摘要', index=False
            )
            
            # PnL历史
            pd.DataFrame(self.results['pnl_history']).to_excel(
                writer, sheet_name='PnL历史', index=False
            )
            
            # 对冲历史
            if self.results['hedge_history']:
                pd.DataFrame(self.results['hedge_history']).to_excel(
                    writer, sheet_name='对冲历史', index=False
                )
            
            # 统计分析
            stats_df = pd.DataFrame([analysis['pnl_statistics']])
            stats_df.to_excel(writer, sheet_name='PnL统计', index=False)
            
            # 绩效指标
            perf_df = pd.DataFrame([analysis['performance_metrics']])
            perf_df.to_excel(writer, sheet_name='绩效指标', index=False)
