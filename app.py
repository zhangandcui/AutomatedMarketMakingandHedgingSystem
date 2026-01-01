"""
自动化做市对冲系统 - Streamlit UI界面
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import config
from data_fetcher import DataFetcher, get_available_symbols
from option_pricing import OptionPosition
from hedge_strategy import Portfolio, HedgeStrategy
from pnl_attribution import PnLAttribution
from report_generator import ReportGenerator


# 页面配置
st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=config.PAGE_ICON,
    layout="wide"
)

# 初始化session state
if 'portfolio' not in st.session_state:
    st.session_state.portfolio = Portfolio()
if 'simulation_results' not in st.session_state:
    st.session_state.simulation_results = None
if 'is_running' not in st.session_state:
    st.session_state.is_running = False

# 初始化市场数据相关的session state
if 'current_price' not in st.session_state:
    st.session_state.current_price = 100.0
if 'volatility' not in st.session_state:
    st.session_state.volatility = 0.25
if 'strike_min' not in st.session_state:
    st.session_state.strike_min = 80.0
if 'strike_max' not in st.session_state:
    st.session_state.strike_max = 120.0
if 'strike_itm' not in st.session_state:
    st.session_state.strike_itm = 95.0
if 'strike_atm' not in st.session_state:
    st.session_state.strike_atm = 100.0
if 'strike_otm' not in st.session_state:
    st.session_state.strike_otm = 105.0


def main():
    """主函数"""
    st.title(config.PAGE_TITLE)
    st.markdown("---")
    
    # 侧边栏
    with st.sidebar:
        st.header("⚙️ 系统设置")
        
        # 代理设置
        st.subheader("网络设置")
        use_proxy = st.checkbox("使用代理", value=config.USE_PROXY)
        if use_proxy:
            st.info(f"代理地址: {config.HTTP_PROXY}")
        else:
            st.info("不使用代理")
        
        # 标的选择
        st.subheader("标的资产")
        symbol = st.selectbox(
            "选择标的",
            get_available_symbols(),
            index=0
        )
        
        # 数据源选择
        st.subheader("数据源设置")
        data_source = st.selectbox(
            "选择数据源",
            ["yfinance", "akshare"],
            index=0,
            help="yfinance: 需要代理访问；akshare: 国内可直接访问（推荐）"
        )
        
        if data_source == "yfinance":
            st.warning("⚠️ yfinance需要代理访问，请确保代理已正确配置")
        else:
            st.info("✅ akshare可直接在国内访问，无需代理")
        
        # 模拟参数（移到数据获取之前）
        st.subheader("模拟参数")
        simulation_days = st.slider(
            "模拟天数",
            min_value=1,
            max_value=365,
            value=30,
            step=1,
            help="支持1天到1年的模拟周期"
        )
        use_real_data = st.checkbox("使用历史数据", value=True)
        st.session_state.use_real_data = use_real_data  # 保存到session_state以便在主内容区使用
        
        # 价格路径模式选择
        price_path_mode = st.selectbox(
            "价格路径模式",
            ['模拟价格路径', '历史价格路径（回测）'],
            index=0,
            help="""
            - **模拟价格路径**：使用几何布朗运动生成随机价格路径，用于蒙特卡洛模拟
            - **历史价格路径（回测）**：使用真实历史价格进行回测，更贴近实际市场表现
            """
        )
        
        # 显示价格路径模式说明
        if price_path_mode == '历史价格路径（回测）':
            st.info("""
            📊 **历史回测模式说明**
            - 将使用真实历史价格路径进行模拟
            - 模拟起始日期 = 当前日期 - 模拟天数
            - 对冲操作时间线中的价格将是真实历史价格
            - 建议使用较长的历史数据周期（至少是模拟天数的2倍）
            - **必须先点击"获取市场数据"按钮获取足够的历史数据**
            """)
        else:
            st.info("""
            🎲 **模拟模式说明**
            - 使用几何布朗运动（GBM）生成随机价格路径
            - 模拟价格与真实市场价格可能不同
            - 适合测试策略在各种可能的价格路径下的表现
            """)
        
        # 如果选择了历史回测模式，检查是否有足够的历史数据
        if price_path_mode == '历史价格路径（回测）' and 'historical_data' in st.session_state:
            available_days = len(st.session_state.historical_data)
            if available_days < simulation_days:
                st.warning(f"⚠️ 当前历史数据不足！需要 {simulation_days} 天，只有 {available_days} 天")
                st.info("请重新获取市场数据，系统会自动获取更多历史数据")
        
        # 获取市场数据按钮
        if st.button("📊 获取市场数据"):
            try:
                with st.spinner(f"正在使用 {data_source} 获取市场数据..."):
                    # 根据模拟天数和价格路径模式动态调整历史数据周期
                    # 历史价格路径模式需要至少2倍模拟天数的数据
                    if price_path_mode == '历史价格路径（回测）':
                        # 回测模式需要更多历史数据
                        if simulation_days <= 30:
                            period = "3mo"  # 至少3个月
                        elif simulation_days <= 90:
                            period = "6mo"  # 至少6个月
                        elif simulation_days <= 180:
                            period = "1y"  # 至少1年
                        elif simulation_days <= 365:
                            period = "2y"  # 至少2年
                        else:
                            period = "5y"  # 最多5年
                    else:
                        # 模拟模式只需要用于计算波动率的数据
                        if simulation_days <= 30:
                            period = "1mo"
                        elif simulation_days <= 90:
                            period = "3mo"
                        elif simulation_days <= 180:
                            period = "6mo"
                        elif simulation_days <= 365:
                            period = "1y"
                        else:
                            period = "2y"
                    
                    fetcher = DataFetcher(symbol, data_source=data_source)
                    # 获取市场数据摘要（传入对应的时间周期）
                    summary = fetcher.get_market_data_summary(period=period)

                    # 检查历史数据是否足够用于回测
                    if price_path_mode == '历史价格路径（回测）':
                        available_days = len(summary['historical_data'])
                        if available_days < simulation_days:
                            st.warning(f"⚠️ 历史数据不足！")
                            st.info(f"需要 {simulation_days} 天数据，但只获取到 {available_days} 天")
                            st.info("建议：增加数据周期或切换到模拟价格路径模式")

                    st.session_state.current_price = float(summary['current_price'])
                    st.session_state.volatility = float(summary['historical_volatility'])
                    st.session_state.historical_data = summary['historical_data']
                    st.session_state.period = period
                    st.session_state.data_start = summary['data_start']
                    st.session_state.data_end = summary['data_end']
                    st.session_state.data_source = summary['data_source']

                    # 根据价格路径模式决定初始组合的基准价格
                    historical_data = summary['historical_data']

                    # 处理多级索引列（yfinance返回的数据格式）
                    if isinstance(historical_data.columns, pd.MultiIndex):
                        # 展平多级索引为单级索引
                        historical_data.columns = historical_data.columns.get_level_values(0)

                    # 更新session_state中的historical_data
                    st.session_state.historical_data = historical_data

                    # 根据价格路径模式决定使用哪个价格作为初始组合的基准
                    if price_path_mode == '历史价格路径（回测）':
                        # 历史回测模式：使用历史数据的最后simulation_days天的起始价格
                        # 例如：获取了128天数据，模拟35天，则使用第93天（128-35）的价格
                        available_days = len(historical_data)
                        if available_days > simulation_days:
                            start_price = float(historical_data['Close'].iloc[available_days - simulation_days])
                            price_source = f"历史数据第{available_days - simulation_days}天价格（回测起始点）"
                        else:
                            # 如果历史数据不足，使用第一个价格
                            start_price = float(historical_data['Close'].iloc[0])
                            price_source = "历史数据起始价格"
                    else:
                        # 模拟价格路径模式：使用当前价格（模拟的起始点）
                        start_price = float(summary['current_price'])
                        price_source = "当前价格（模拟起始点）"

                    # 计算行权价范围（基于起始价格±20%）
                    st.session_state.start_price = start_price
                    st.session_state.strike_min = float(start_price * 0.8)
                    st.session_state.strike_max = float(start_price * 1.2)
                    st.session_state.strike_itm = float(start_price * 0.95)
                    st.session_state.strike_atm = float(start_price)
                    st.session_state.strike_otm = float(start_price * 1.05)

                    # 自动构建初始组合（根据价格路径模式选择基准价格）
                    from option_pricing import OptionPricing

                    # 重置组合
                    st.session_state.portfolio = Portfolio()

                    # 创建期权定价器
                    pricing = OptionPricing()

                    # 构建一个典型的做市策略组合：
                    # 1. 卖出平值看涨期权（ATM Call）- 收取权利金
                    # 2. 卖出平值看跌期权（ATM Put）- 收取权利金
                    # 3. 买入虚值看涨期权（OTM Call）- 保护上行风险
                    # 4. 买入虚值看跌期权（OTM Put）- 保护下行风险

                    # 添加卖出平值看涨期权
                    atm_call_position = OptionPosition(
                        option_type='call',
                        strike=start_price,
                        expiry=simulation_days / 365,
                        quantity=-10,  # 卖出10手
                        underlying_price=start_price,
                        volatility=summary['historical_volatility'],
                        risk_free_rate=config.RISK_FREE_RATE
                    )
                    st.session_state.portfolio.add_position(atm_call_position)

                    # 添加卖出平值看跌期权
                    atm_put_position = OptionPosition(
                        option_type='put',
                        strike=start_price,
                        expiry=simulation_days / 365,
                        quantity=-10,  # 卖出10手
                        underlying_price=start_price,
                        volatility=summary['historical_volatility'],
                        risk_free_rate=config.RISK_FREE_RATE
                    )
                    st.session_state.portfolio.add_position(atm_put_position)

                    # 添加买入虚值看涨期权（保护）
                    otm_call_strike = start_price * 1.1  # 虚值10%
                    otm_call_position = OptionPosition(
                        option_type='call',
                        strike=otm_call_strike,
                        expiry=simulation_days / 365,
                        quantity=5,  # 买入5手
                        underlying_price=start_price,
                        volatility=summary['historical_volatility'],
                        risk_free_rate=config.RISK_FREE_RATE
                    )
                    st.session_state.portfolio.add_position(otm_call_position)

                    # 添加买入虚值看跌期权（保护）
                    otm_put_strike = start_price * 0.9  # 虚值10%
                    otm_put_position = OptionPosition(
                        option_type='put',
                        strike=otm_put_strike,
                        expiry=simulation_days / 365,
                        quantity=5,  # 买入5手
                        underlying_price=start_price,
                        volatility=summary['historical_volatility'],
                        risk_free_rate=config.RISK_FREE_RATE
                    )
                    st.session_state.portfolio.add_position(otm_put_position)

                    st.success(f"✅ 成功使用 {summary['data_source']} 获取 {symbol} 的市场数据！")
                    st.info(f"📅 数据周期: {period}（基于 {simulation_days} 天模拟，{price_path_mode}）")
                    st.info(f"🎯 已自动构建初始组合（基于{price_source} ${start_price:.2f}）")
                    st.info(f"""
                    **初始组合详情：**
                    - 卖出10手平值看涨期权 (K=${start_price:.2f})
                    - 卖出10手平值看跌期权 (K=${start_price:.2f})
                    - 买入5手虚值看涨期权 (K=${otm_call_strike:.2f})
                    - 买入5手虚值看跌期权 (K=${otm_put_strike:.2f})
                    - 到期天数: {simulation_days} 天
                    """)
                    
            except Exception as e:
                error_msg = str(e)
                st.error(f"获取数据失败: {error_msg}")
                
                # 检查是否是频率限制错误
                if 'rate limit' in error_msg.lower() or 'too many requests' in error_msg.lower():
                    st.warning("""
                    ⚠️ **遇到API频率限制**
                    
                    yfinance API有请求频率限制。您可以：
                    1. 切换到akshare数据源（推荐，国内可直接访问）
                    2. 等待几分钟后重试
                    3. 取消勾选"使用历史数据"选项，使用模拟数据运行
                    4. 减少数据请求频率
                    """)
                else:
                    st.info(f"""
                    💡 **建议解决方案**
                    
                    如果无法获取实时数据，您可以：
                    1. 切换到akshare数据源（推荐，国内可直接访问）
                    2. 取消勾选"使用历史数据"选项
                    3. 系统将使用模拟数据进行演示
                    4. 默认波动率将设置为25%
                    """)
        
        # 对冲参数
        st.subheader("对冲参数")
        hedge_interval = st.slider(
            "对冲间隔（天）",
            min_value=1,
            max_value=30,
            value=1,
            step=1,
            help="每隔多少天检查一次是否需要对冲（仅时间驱动）"
        )
        delta_threshold = st.slider(
            "Delta阈值",
            min_value=10,
            max_value=200,
            value=50,
            step=10,
            help="当|净Delta|超过此值时立即对冲（阈值驱动）"
        )
        transaction_cost = st.slider(
            "交易成本（%）",
            min_value=0.01,
            max_value=1.0,
            value=0.1,
            step=0.01
        ) / 100
    
    # 主内容区
    tab1, tab2, tab3 = st.tabs(["📊 组合构建", "📈 实时监控", "📋 分析报告"])
    
    # Tab 1: 组合构建
    with tab1:
        st.header("构建期权组合")
        
        # 显示模拟参数提示
        if 'simulation_days' in locals():
            st.info(f"""
            💡 **模拟参数说明**
            - 当前模拟周期：{simulation_days} 天
            - 期权到期天数可以与模拟天数不同
            - **到期天数 < 模拟天数**：期权将在模拟期间到期，之后使用内在价值计算
            - **到期天数 = 模拟天数**：期权在模拟结束时刚好到期
            - **到期天数 > 模拟天数**：期权在整个模拟期间都未到期
            """)
        
        # 显示当前价格信息
        if 'current_price' in st.session_state:
            current_price = st.session_state.current_price
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("当前价格", f"${current_price:.2f}")
            col2.metric("实值行权价", f"${current_price * 0.95:.2f}")
            col3.metric("平值行权价", f"${current_price:.2f}")
            col4.metric("虚值行权价", f"${current_price * 1.05:.2f}")
            st.markdown("---")
        
        # 添加期权持仓
        col1, col2, col3 = st.columns(3)
        
        with col1:
            option_type = st.selectbox("期权类型", ["call", "put"])
            
            # 如果有市场数据，提供快捷选择和范围限制
            if 'current_price' in st.session_state:
                strike_options = ["自定义", "实值(ITM)", "平值(ATM)", "虚值(OTM)"]
                strike_option = st.selectbox("行权价选项", strike_options)
                
                if strike_option == "自定义":
                    strike = st.number_input(
                        "行权价",
                        min_value=st.session_state.strike_min,
                        max_value=st.session_state.strike_max,
                        value=st.session_state.strike_atm,
                        step=0.5
                    )
                elif strike_option == "实值(ITM)":
                    strike = st.session_state.strike_itm
                    st.info(f"行权价: ${strike:.2f} (实值)")
                elif strike_option == "平值(ATM)":
                    strike = st.session_state.strike_atm
                    st.info(f"行权价: ${strike:.2f} (平值)")
                else:  # 虚值(OTM)
                    strike = st.session_state.strike_otm
                    st.info(f"行权价: ${strike:.2f} (虚值)")
            else:
                strike = st.number_input("行权价", value=100.0, step=1.0)
                st.warning("⚠️ 建议先获取市场数据以设置合理的行权价范围")
        
        with col2:
            expiry_days = st.number_input(
                "到期天数", 
                value=30, 
                min_value=1, 
                max_value=365,
                help="期权到期天数，可以与模拟天数不同。到期后期权将使用内在价值计算。"
            )
            quantity = st.number_input("数量", value=10, step=1, help="正数=买入（多头），负数=卖出（空头）")
        
        with col3:
            volatility = st.number_input(
                "波动率",
                value=st.session_state.get('volatility', 0.25),
                min_value=0.01,
                max_value=2.0,
                step=0.01,
                format="%.2f"
            )
        
        # 添加按钮
        if st.button("添加持仓"):
            if 'current_price' not in st.session_state:
                st.warning("⚠️ 未获取市场数据，将使用默认价格 $100")
                st.session_state.current_price = 100.0
            
            # 验证行权价是否在合理范围内
            if 'strike_min' in st.session_state and 'strike_max' in st.session_state:
                if strike < st.session_state.strike_min or strike > st.session_state.strike_max:
                    st.warning(f"⚠️ 行权价 ${strike:.2f} 超出建议范围 (${st.session_state.strike_min:.2f} - ${st.session_state.strike_max:.2f})")
                    st.info("建议选择更接近当前价格的行权价以获得更合理的期权定价")
                    # 仍然允许添加，但给出警告
            
            position = OptionPosition(
                option_type=option_type,
                strike=strike,
                expiry=expiry_days / 365,
                quantity=quantity,
                underlying_price=st.session_state.current_price,
                volatility=volatility
            )
            st.session_state.portfolio.add_position(position)
            
            # 根据数量正负显示不同的提示
            action = "买入" if quantity > 0 else "卖出"
            st.success(f"已{action}{abs(quantity)}手{option_type}期权（行权价=${strike:.2f}）")
        
        # 显示当前组合
        st.subheader("当前组合")
        if st.session_state.portfolio.positions:
            portfolio_data = []
            for i, pos in enumerate(st.session_state.portfolio.positions):
                greeks = pos.get_greeks()
                # 显示持仓方向
                direction = "多头" if pos.quantity > 0 else "空头"
                portfolio_data.append({
                    "方向": direction,
                    "类型": pos.option_type,
                    "行权价": pos.strike,
                    "到期天数": int(pos.expiry * 365),
                    "数量": pos.quantity,
                    "Delta": round(float(greeks['delta']), 4),
                    "Gamma": round(float(greeks['gamma']), 4),
                    "Theta": round(float(greeks['theta']), 4),
                    "价值": round(float(pos.get_value()), 2)
                })
            
            df = pd.DataFrame(portfolio_data)
            st.dataframe(df, width='stretch')
            
            # 组合摘要
            summary = st.session_state.portfolio.get_portfolio_summary()
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Net Delta", f"{summary['net_delta']:.2f}")
            col2.metric("Net Gamma", f"{summary['net_gamma']:.4f}")
            col3.metric("Net Theta", f"{summary['net_theta']:.2f}")
            col4.metric("组合价值", f"${summary['portfolio_value']:,.2f}")
        
        else:
            st.info("暂无持仓，请添加期权持仓")
        
        # 显示历史数据图表（如果使用了历史数据）
        if st.session_state.get('use_real_data', False) and 'historical_data' in st.session_state and st.session_state.historical_data is not None:
            st.markdown("---")
            st.subheader("📈 历史价格数据")
            
            historical_data = st.session_state.historical_data
            
            # 处理多级索引列（yfinance返回的数据格式）
            if isinstance(historical_data.columns, pd.MultiIndex):
                # 展平多级索引为单级索引
                historical_data.columns = historical_data.columns.get_level_values(0)
            
            if isinstance(historical_data, pd.DataFrame) and 'Close' in historical_data.columns:
                # 创建历史价格图表
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=historical_data.index,
                    y=historical_data['Close'],
                    mode='lines',
                    name='历史价格',
                    line=dict(color='#2E86AB', width=2)
                ))
                
                fig.update_layout(
                    title=f"{symbol} 历史价格走势",
                    xaxis_title="日期",
                    yaxis_title="价格 ($)",
                    hovermode='x unified',
                    template='plotly_white',
                    height=400
                )
                
                st.plotly_chart(fig, width='stretch')
                
                # 显示历史数据统计信息
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("最高价", f"${historical_data['Close'].max().item():.2f}")
                col2.metric("最低价", f"${historical_data['Close'].min().item():.2f}")
                col3.metric("平均价", f"${historical_data['Close'].mean().item():.2f}")
                col4.metric("波动率", f"{st.session_state.volatility*100:.2f}%")
                
                st.info(f"💡 当前已获取 {len(historical_data)} 天的历史数据，您可以选择使用这些数据进行回测模拟")
            else:
                st.error("❌ 数据格式不正确！需要包含 'Close' 列的 DataFrame")
        
        # 运行模拟
        st.markdown("---")
        st.subheader("运行模拟")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            run_button = st.button("🚀 开始运行", type="primary", disabled=st.session_state.is_running)
        with col2:
            reset_button = st.button("🔄 重置组合")
        
        if reset_button:
            st.session_state.portfolio = Portfolio()
            st.session_state.simulation_results = None
            st.rerun()
        
        if run_button:
            if not st.session_state.portfolio.positions:
                st.warning("请先添加期权持仓！")
            else:
                st.session_state.is_running = True
                run_simulation(
                    symbol=symbol,
                    hedge_interval=hedge_interval,
                    delta_threshold=delta_threshold,
                    transaction_cost=transaction_cost,
                    simulation_days=simulation_days,
                    use_real_data=use_real_data,
                    data_source=data_source,
                    price_path_mode=price_path_mode
                )
                st.session_state.is_running = False
    
    # Tab 2: 实时监控
    with tab2:
        st.header("实时监控")
        
        if st.session_state.simulation_results is None:
            st.info("请先运行模拟")
        else:
            results = st.session_state.simulation_results
            
            # 关键指标
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("总PnL", f"${results['total_pnl']:,.2f}")
            col2.metric("净PnL", f"${results['net_pnl']:,.2f}")
            col3.metric("Delta PnL", f"${results['delta_pnl']:,.2f}")
            col4.metric("Gamma PnL", f"${results['gamma_pnl']:,.2f}")
            col5.metric("Theta PnL", f"${results['theta_pnl']:,.2f}")
            
            # 交易成本
            st.metric("交易成本", f"${results['transaction_cost']:,.2f}")
            
            # PnL说明
            with st.expander("💡 PnL指标说明"):
                # 显示价格路径模式信息
                price_mode = st.session_state.get('price_path_mode', '模拟价格路径')
                if price_mode == '历史价格路径（回测）':
                    st.info(f"""
                    📊 **当前模式：历史价格路径回测**
                    - 对冲操作时间线中的价格是真实历史价格
                    - PnL结果基于真实市场表现
                    - 更贴近实际交易场景
                    """)
                else:
                    st.info(f"""
                    🎲 **当前模式：模拟价格路径**
                    - 对冲操作时间线中的价格是模拟生成的随机价格
                    - 使用几何布朗运动（GBM）模型
                    - 适合测试策略在各种可能的价格路径下的表现
                    """)
                
                st.markdown("""
                **Delta PnL**：标的资产价格变动带来的盈亏
                - 计算公式：Delta PnL = 净Delta × 价格变化量
                - 示例：持有100手期权（Delta=0.5），价格变化$3 → Delta PnL = 50 × $3 = $150
                - **这是绝对金额，不是百分比，大于100是正常的**
                
                **Gamma PnL**：价格变化的二阶效应（凸性）
                - 计算公式：Gamma PnL = 0.5 × Gamma × (价格变化量)²
                
                **Theta PnL**：时间衰减带来的盈亏
                - 计算公式：Theta PnL = Theta × 时间变化
                
                **净PnL**：总PnL - 交易成本
                """)
            
            # PnL归因图
            st.subheader("PnL归因分析")
            pnl_attr = PnLAttribution(results['pnl_history'], results['hedge_history'])
            
            col1, col2 = st.columns(2)
            with col1:
                fig1 = pnl_attr.plot_pnl_attribution()
                st.plotly_chart(fig1, width='stretch')
            
            with col2:
                fig2 = pnl_attr.plot_pnl_breakdown()
                st.plotly_chart(fig2, width='stretch')
            
            # 对冲时间线
            st.subheader("对冲操作时间线")
            fig3 = pnl_attr.plot_hedge_timeline()
            st.plotly_chart(fig3, width='stretch')
    
    # Tab 3: 分析报告
    with tab3:
        st.header("分析报告")
        
        if st.session_state.simulation_results is None:
            st.info("请先运行模拟")
        else:
            results = st.session_state.simulation_results
            
            # 获取组合信息
            portfolio_info = {
                'num_positions': len(st.session_state.portfolio.positions),
                'underlying_position': st.session_state.portfolio.underlying_position
            }
            
            # 使用 ReportGenerator 生成详细报告
            report_gen = ReportGenerator(results, portfolio_info)
            
            # 生成 Markdown 报告
            markdown_report = report_gen.generate_markdown_report()
            st.markdown(markdown_report)
            
            # 详细数据表
            st.subheader("详细数据")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("### PnL分解")
                # 使用 PnLAttribution 获取数据表
                pnl_attr = PnLAttribution(results['pnl_history'], results['hedge_history'])
                pnl_df = pnl_attr.get_pnl_breakdown()
                st.dataframe(pnl_df, width='stretch')
            
            with col2:
                st.write("### 对冲历史")
                if results['hedge_history']:
                    hedge_df = pd.DataFrame(results['hedge_history'])
                    st.dataframe(hedge_df, width='stretch')
            
            # 导出按钮
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("📥 导出Excel"):
                    filename = f"pnl_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                    report_gen.export_to_excel(filename)
                    st.success(f"已导出到 {filename}")
            
            with col2:
                if st.button("📄 导出JSON"):
                    filename = f"pnl_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    report_gen.export_to_json(filename)
                    st.success(f"已导出到 {filename}")
            
            with col3:
                if st.button("📋 复制报告"):
                    st.code(markdown_report, language=None)


def run_simulation(symbol: str, hedge_interval: int, delta_threshold: float,
                  transaction_cost: float, simulation_days: int, use_real_data: bool, 
                  data_source: str = None, price_path_mode: str = '模拟价格路径'):
    """运行模拟"""
    try:
        # 获取数据源，如果没有指定则使用session_state中的值
        if data_source is None:
            data_source = st.session_state.get('data_source', 'yfinance')
        
        # 创建数据获取器（始终需要创建，因为simulate_price_path是DataFetcher的方法）
        fetcher = DataFetcher(symbol, data_source=data_source)
        
        # 如果已经通过"获取市场数据"按钮获取了当前价格和历史数据，直接使用
        if 'current_price' in st.session_state and use_real_data:
            current_price = st.session_state.current_price
            historical_data = st.session_state.historical_data
            volatility = st.session_state.volatility
            period = st.session_state.get('period', '3mo')
            st.info(f"使用已获取的市场数据（{period}）")
        else:
            # 获取当前价格
            try:
                current_price = fetcher.get_current_price()
            except Exception as e:
                st.warning(f"无法获取实时价格: {e}")
                st.info("使用默认价格 $100 进行模拟")
                current_price = 100.0
            
            # 获取波动率和历史数据
            if use_real_data:
                try:
                    # 根据模拟天数动态计算需要获取的历史数据周期
                    # yfinance支持的周期: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
                    if simulation_days <= 30:
                        period = "1mo"
                    elif simulation_days <= 90:
                        period = "3mo"
                    elif simulation_days <= 180:
                        period = "6mo"
                    else:
                        period = "1y"
                    
                    historical_data = fetcher.fetch_historical_data(period=period)
                    volatility = fetcher.calculate_volatility(historical_data)
                    st.info(f"使用历史数据（{period}）")
                    
                except Exception as e:
                    st.warning(f"无法获取历史数据: {e}")
                    st.info("使用默认波动率 25% 进行模拟")
                    volatility = config.DEFAULT_VOLATILITY
                    historical_data = None
                    period = None
            else:
                volatility = config.DEFAULT_VOLATILITY
                historical_data = None
                period = None
        
        # 计算模拟的起始日期（当前日期减去模拟天数）
        # 这样对冲历史的时间戳就是从过去开始，而不是当前时间
        start_date = datetime.now() - timedelta(days=simulation_days)
        # 设置为交易日的9:30
        start_date = start_date.replace(hour=9, minute=30, second=0, microsecond=0)
        st.info(f"模拟起始日期: {start_date.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # 根据价格路径模式生成价格路径
        if price_path_mode == '历史价格路径（回测）':
            # 使用历史价格路径
            if historical_data is None or len(historical_data) < simulation_days:
                st.error("历史数据不足，无法使用历史价格路径模式！")
                st.info(f"需要至少 {simulation_days} 天的历史数据，当前只有 {len(historical_data) if historical_data is not None else 0} 天")
                st.info("建议：增加历史数据获取周期，或切换到模拟价格路径模式")
                st.session_state.is_running = False
                return
            
            # 从历史数据中提取最后simulation_days天的价格
            # 假设historical_data是DataFrame，包含'Close'列
            if isinstance(historical_data, pd.DataFrame):
                price_path = historical_data['Close'].tail(simulation_days).values
                st.success(f"✅ 使用历史价格路径（{simulation_days}天）")
                st.info("📊 对冲操作时间线中的价格将是真实历史价格")
            else:
                st.error("历史数据格式错误，无法使用历史价格路径模式")
                st.session_state.is_running = False
                return
        else:
            # 使用模拟价格路径（几何布朗运动）
            price_path = fetcher.simulate_price_path(
                current_price=current_price,
                volatility=volatility,
                days=simulation_days
            )
            st.success(f"✅ 使用模拟价格路径（GBM模型）")
            st.info("🎲 对冲操作时间线中的价格是模拟生成的随机价格")
        
        # 创建对冲策略
        hedge_strategy = HedgeStrategy(
            portfolio=st.session_state.portfolio,
            hedge_interval=hedge_interval,
            delta_threshold=delta_threshold,
            transaction_cost=transaction_cost
        )
        
        # 运行模拟
        with st.spinner("正在运行模拟..."):
            results = hedge_strategy.run_simulation(price_path, dt=1/252, start_date=start_date)
        
        # 保存结果
        st.session_state.simulation_results = results
        st.session_state.price_path = price_path
        st.session_state.volatility = volatility
        st.session_state.price_path_mode = price_path_mode  # 保存价格路径模式
        
        st.success("模拟完成！")
        
    except Exception as e:
        st.error(f"模拟失败: {e}")
        st.session_state.is_running = False


if __name__ == "__main__":
    main()
