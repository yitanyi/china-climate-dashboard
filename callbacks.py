# callbacks.py
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
from dash import Input, Output, State, callback_context, dash_table
from scipy.stats import gaussian_kde
import os
import plotly.io as pio
from config import CITIES_DATA
from utils.data_fetcher import fetch_weather_data
from utils.helpers import image_to_base64

def create_precipitation_animation(df, day_offset, city, year):
    if df['precip'].max() == 0:
        fig = go.Figure()
        fig.update_layout(
            title={'text': f'{city}{year}年无降水数据', 'font': {'size': 12, 'color': 'black'}},
            xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[dict(text="无降水数据可用", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False, font=dict(size=14))],
            height=390
        )
        return fig
    max_precip_day = df.loc[df['precip'].idxmax()]
    max_date = max_precip_day['date']
    start_date = max_date - pd.Timedelta(days=15)
    end_date = max_date + pd.Timedelta(days=15)
    animation_df = df[(df['date'] >= start_date) & (df['date'] <= end_date)].copy()
    day_offset = max(0, min(day_offset, len(animation_df)-1))
    current_date = start_date + pd.Timedelta(days=day_offset)
    anim_fig = go.Figure()
    colors = ['#e6f5ff', '#99d6ff', '#4db8ff', '#0099ff', '#0066cc', '#004c99']
    anim_fig.add_trace(go.Bar(
        x=animation_df['date'], y=animation_df['precip'],
        marker_color=animation_df['precip'].apply(lambda x: colors[min(int(x / 20 * len(colors)), len(colors)-1)] if x > 0 else '#f0f0f0'),
        hovertemplate='日期: %{x}<br>降水量: %{y}mm<extra></extra>', name='降水量'
    ))
    anim_fig.add_trace(go.Scatter(
        x=animation_df['date'], y=animation_df['t_mean'],
        mode='lines+markers', line=dict(color='#DE6A69', width=2), marker=dict(size=4),
        yaxis='y2', name='平均温度', hovertemplate='日期: %{x}<br>温度: %{y}°C<extra></extra>'
    ))
    anim_fig.update_layout(
        shapes=[
            dict(type="line", x0=max_date, y0=0, x1=max_date, y1=1, yref="paper", line=dict(color="#EE9D9F", width=2, dash="dash")),
            dict(type="line", x0=start_date + pd.Timedelta(days=day_offset), y0=0, x1=start_date + pd.Timedelta(days=day_offset), y1=1, yref="paper", line=dict(color="#EA9E58", width=3))
        ],
        annotations=[
            dict(x=max_date, y=1.02, xref="x", yref="paper", text="最大降水日", showarrow=False, font=dict(size=10, color='black')),
            dict(x=start_date + pd.Timedelta(days=day_offset), y=-0.1, xref="x", yref="paper", text=f"第{day_offset}天", showarrow=False, font=dict(size=10, color='black'))
        ],
        title={'text': f'{city}{year}年最大降水量过程演变<br>最大降水日: {max_date.strftime("%Y-%m-%d")} ({max_precip_day["precip"]}mm)', 'font': {'size': 10, 'color': 'black'}},
        xaxis_title='日期', yaxis_title='降水量 (mm)',
        xaxis=dict(type='date', tickangle=-45, tickfont={'size': 8, 'color': 'black'}, title_font={'size': 9, 'color': 'black'}, gridcolor='rgba(255,255,255,0.2)', linecolor='grey', zerolinecolor='rgba(255,255,255,0.5)'),
        yaxis=dict(tickfont={'size': 8, 'color': 'black'}, range=[0, animation_df['precip'].max() * 1.2], title_font={'size': 9, 'color': 'black'}, gridcolor='rgba(255,255,255,0.2)', linecolor='grey', zerolinecolor='rgba(255,255,255,0.5)'),
        yaxis2=dict(title='温度 (°C)', overlaying='y', side='right', showgrid=False, tickfont={'size': 8, 'color': 'black'}, range=[animation_df['t_mean'].min() - 5, animation_df['t_mean'].max() + 5], title_font={'size': 9, 'color': 'black'}, linecolor='grey', zerolinecolor='rgba(255,255,255,0.5)'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.8, font={'size': 9, 'color': 'black'}),
        margin=dict(l=20, r=20, t=40, b=10), height=295, width=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='black')
    )
    return anim_fig


def register_callbacks(app):
    @app.callback(
        Output('app-container', 'className'),
        [Input('start-explore-btn', 'n_clicks')],
        prevent_initial_call=True
    )
    def toggle_interface(n_clicks):
        if n_clicks and n_clicks > 0:
            return "app-container slide-left"
        return "app-container slide-right"

    @app.callback(
        [Output('data-status', 'children'),
         Output('year-temp-plot', 'figure'),
         Output('raincloud-temp-plot', 'figure'),
         Output('radial-temp-plot', 'figure'),
         Output('precipitation-histogram', 'figure'),
         Output('wind-rose-precipitation', 'figure'),
         Output('wind-rose-season', 'figure'),
         Output('precipitation-ridge-plot', 'figure'),
         Output('temp-precip-heatmap', 'figure'),
         Output('precipitation-contour', 'figure'),
         Output('wind-plot', 'figure'),
         Output('wind-radial-plot', 'figure'),
         Output('data-table', 'children'),
         Output('temp-sankey-plot', 'figure'),
         Output('season-temp-bar', 'figure'),
         Output('precip-animation-plot', 'figure'),
         Output('wind-temp-scatter', 'figure'),
         Output('wind-vector-field', 'figure'),
         Output('season-wind-bar', 'figure'),
         Output('temp-precip-wind-3d', 'figure'),
         Output('precip-wind-ridge', 'figure'),
         Output('temp-decomposition-plot', 'figure')],
        [Input('fetch-data-btn', 'n_clicks'),
         Input('city-selector', 'value'),
         Input('year-selector', 'value'),
         Input('precip-animation-slider', 'value')],
        prevent_initial_call=False
    )
    def update_data(n_clicks, city, year, day_offset):
    
        ctx = callback_context
        trigger_id = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None
      
        df = fetch_weather_data(city, year)
        
        if df is None:
            return "数据获取失败，请重试或检查网络连接", {}, {}, {}, {}, {}, {}, {}, ""
        
   
        status = f"已加载 {city} {year}年数据，共{len(df)}条记录"
    
        animation_df = df.copy()
        animation_df['day_of_year'] = animation_df['date'].dt.dayofyear

        temp_fig = go.Figure()

       
        temp_fig.add_trace(go.Scatter(
            x=animation_df['date'], 
            y=animation_df['t_max'], 
            mode='markers',
            name='最高温', 
            marker=dict(
                color='#519D78',
                size=6,
                opacity=0.7,
                line=dict(width=1, color="#248969")
            )
        ))

   
        temp_fig.add_trace(go.Scatter(
            x=animation_df['date'], 
            y=animation_df['t_mean'], 
            mode='markers',
            name='平均温', 
            marker=dict(
                color='#e7d08e',
                size=8,
                opacity=0.7,
                line=dict(width=1, color='#C4E9CA')
            )
        ))

    
        temp_fig.add_trace(go.Scatter(
            x=animation_df['date'], 
            y=animation_df['t_min'], 
            mode='markers',
            name='最低温', 
            marker=dict(
                color='#24a17c',
                size=6,
                opacity=0.7,
                line=dict(width=1, color='#5385BD')
            )
        ))

      
        frames = []
        for day in range(1, 366):
            frame_data = []
         
            frame_data.append(go.Scatter(
                x=animation_df[animation_df['day_of_year'] <= day]['date'],
                y=animation_df[animation_df['day_of_year'] <= day]['t_max'],
                mode='markers',
                marker=dict(color='#519D78', size=6, opacity=0.7)
            ))
          
            frame_data.append(go.Scatter(
                x=animation_df[animation_df['day_of_year'] <= day]['date'],
                y=animation_df[animation_df['day_of_year'] <= day]['t_mean'],
                mode='markers',
                marker=dict(color='#e7d08e', size=8, opacity=0.7)
            ))
         
            frame_data.append(go.Scatter(
                x=animation_df[animation_df['day_of_year'] <= day]['date'],
                y=animation_df[animation_df['day_of_year'] <= day]['t_min'],
                mode='markers',
                marker=dict(color='#24a17c', size=6, opacity=0.7)
            ))
            
            frames.append(go.Frame(data=frame_data, name=str(day)))

        temp_fig.frames = frames

    
        temp_fig.update_layout(
            updatemenus=[{
                'font': {
                'size': 8,  
                'color': 'black'  
            },
                'type': 'buttons',
                'showactive': False,
                'buttons': [{
                    'label': '播放',
                    'method': 'animate',
                    'args': [None, {
                        'frame': {'duration': 50, 'redraw': True},
                        'fromcurrent': True,
                        'transition': {'duration': 30}
                    }]
                }]
            }],
    
            title={
                'text': f'{city}{year}年温度变化',
                'font': {'size': 10, 'color': 'black'}
            },
            xaxis_title='日期',
            xaxis={
                'tickfont': {'size': 9, 'color': 'black'},
                'title_font': {'size': 9, 'color': 'black'},
                'showgrid': False,
                'showline': True,
                'linecolor': 'grey',
                'linewidth': 1,
                'mirror': False,
                'zeroline': False,
                'gridcolor': 'rgba(255, 255, 255, 0.2)',
                'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
            },
            yaxis_title='温度 (°C)',
            yaxis={
                'tickfont': {'size': 9, 'color': 'black'},
                'title_font': {'size': 9, 'color': 'black'},
                'gridcolor': 'rgba(255, 255, 255, 0.2)',
                'gridwidth': 1,
                'griddash': 'dash',
                'showline': True,
                'linecolor': 'grey',
                'linewidth': 1,
                'mirror': False,
                'zeroline': False,
                'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
            },
            legend={
                'font': {'size': 9, 'color': 'black'},
                'bgcolor': 'rgba(0, 0, 0, 0)',
                'bordercolor': 'rgba(0, 0, 0, 0)',
                'borderwidth': 1,
                'x': 0.02,
                'y': 0.98,
                'xanchor': 'left',
                'yanchor': 'top'
            },
            hovermode='x unified',
            hoverlabel=dict(
                bgcolor='rgba(0, 0, 0, 0.5)',
                font_size=11,
                font_color='white',
                bordercolor='rgba(255, 255, 255, 0.7)',
                font_family='Arial'
            ),
            margin=dict(l=10, r=10, t=50, b=50), 
            width=400,
            height=350,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )

         
        try:
       
            ts_data = df.set_index('date')['t_mean']
            
      
        
            ts_data = ts_data.asfreq('D').ffill()

            if len(ts_data) > 10:  
              
                trend = ts_data.rolling(window=30, center=True, min_periods=1).mean()
                
            
                detrended = ts_data - trend
                
            
                monthly_seasonal = detrended.groupby(detrended.index.month).mean()
             
                seasonal = pd.Series(index=ts_data.index, 
                                data=[monthly_seasonal[month] for month in ts_data.index.month])
                
          
                residual = detrended - seasonal
                
                decomposition_fig = make_subplots(
                    rows=3, cols=1,
                    subplot_titles=('趋势成分 (30天移动平均)', '季节性成分 (月度平均)', '残差成分'),
                    vertical_spacing=0.12,
                    shared_xaxes=True
                )
                
            
                decomposition_fig.add_trace(
                    go.Scatter(x=trend.index, y=trend, 
                            mode='lines', name='趋势', line=dict(color='#c4bb7e', width=2)),
                    row=1, col=1
                )
                
           
                decomposition_fig.add_trace(
                    go.Scatter(x=ts_data.index, y=ts_data, 
                            mode='lines', name='原始数据', 
                            line=dict(color='rgba(255, 255, 255, 0.2)', width=1),
                            showlegend=False),
                    row=1, col=1
                )
                
           
                decomposition_fig.add_trace(
                    go.Scatter(x=seasonal.index, y=seasonal, 
                            mode='lines', name='季节性', line=dict(color='#e0caa3', width=2)),
                    row=2, col=1
                )
                
          
                decomposition_fig.add_trace(
                    go.Scatter(x=residual.index, y=residual, 
                            mode='lines', name='残差', line=dict(color='#564e3b', width=2)),
                    row=3, col=1
                )
                
            
                decomposition_fig.update_layout(
                    title={
                        'text': f'{city}{year}年温度时间序列分解',
                        'font': {'size': 10,'color': 'black'},
                        'y': 0.94
                    },
                    height=350,
                    showlegend=False,
                    margin=dict(l=20, r=20, t=40, b=40),
                    plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black')  
                )
                
          
                decomposition_fig.update_yaxes(
                title_text="温度 (°C)", 
                    row=1, col=1, 
                    title_font={'size': 8, 'color': 'black'},
                    tickfont={'size': 7, 'color': 'black'},
                    gridcolor='rgba(255, 255, 255, 0.2)',
                    linecolor='grey',
                    zerolinecolor='rgba(255, 255, 255, 0.5)'
                )
                decomposition_fig.update_yaxes(
                    title_text="温度 (°C)", 
                    row=2, col=1, 
                    title_font={'size': 8, 'color': 'black'},
                    tickfont={'size': 7, 'color': 'black'},
                    gridcolor='rgba(255, 255, 255, 0.2)',
                    linecolor='grey',
                    zerolinecolor='rgba(255, 255, 255, 0.5)'
                )
                decomposition_fig.update_yaxes(
                title_text="温度 (°C)", 
                    row=3, col=1, 
                    title_font={'size': 8, 'color': 'black'},
                    tickfont={'size': 7, 'color': 'black'},
                    gridcolor='rgba(255, 255, 255, 0.2)',
                    linecolor='grey',
                    zerolinecolor='rgba(255, 255, 255, 0.5)'
                )
                decomposition_fig.update_xaxes(
                    title_text="日期", 
                    row=3, col=1, 
                    title_font={'size': 8, 'color': 'black'},
                    tickfont={'size': 7, 'color': 'black'},
                    gridcolor='rgba(255, 255, 255, 0.2)',
                    linecolor='grey',
                    zerolinecolor='rgba(255, 255, 255, 0.5)'
                )
                
                for annotation in decomposition_fig.layout.annotations:
                    annotation.font.size = 8
                    
            else:
              
                decomposition_fig = make_subplots(rows=3, cols=1, vertical_spacing=0.2)
                decomposition_fig.update_layout(
                    title={'text': f'{city}{year}年温度时间序列分解', 'font': {'size': 10}},
                    height=350,
                    annotations=[
                        dict(text="数据量不足", x=0.5, y=0.8, showarrow=False, 
                            font=dict(size=10), row=1, col=1),
                        dict(text="需要更多数据", x=0.5, y=0.45, showarrow=False, 
                            font=dict(size=10), row=2, col=1),
                        dict(text=f"当前数据: {len(ts_data)}天", x=0.5, y=0.1, showarrow=False, 
                            font=dict(size=10), row=3, col=1)
                    ],
                plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
                )
                
        except Exception as e:
            print(f"时间序列分解错误: {e}")
           
            decomposition_fig = make_subplots(rows=3, cols=1, vertical_spacing=0.2)
            decomposition_fig.update_layout(
                title={'text': f'{city}{year}年温度时间序列分解', 'font': {'size': 10}},
                height=350,
                annotations=[
                    dict(text="分解过程出错", x=0.5, y=0.8, showarrow=False, 
                        font=dict(size=10), row=1, col=1),
                    dict(text="请检查数据完整性", x=0.5, y=0.45, showarrow=False, 
                        font=dict(size=10), row=2, col=1),
                    dict(text=f"错误: {str(e)[:30]}", x=0.5, y=0.1, showarrow=False, 
                        font=dict(size=8), row=3, col=1)
                ],
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
            )
    







        raincloud_fig = make_subplots(rows=1, cols=1)

      
        months = df.groupby('month')['t_mean']
        month_names = ['一月', '二月', '三月', '四月', '五月', '六月', 
                '七月', '八月', '九月', '十月', '十一月', '十二月']

    
        custom_colors = [
            '#01844F', '#b0d65c', '#605846', '#04579B', '#3492B2', 
            '#6FCBCA', '#4DBBD6', '#BCF4C5', '#5BB85B', '#92C2A6',
            '#7195C5', '#414985'
        ]



      
        for i, (month, data) in enumerate(months):
            month_name = month_names[month-1]
            
        
            base_color = custom_colors[i % len(custom_colors)]
            
            
        
            violin_color = base_color
            box_color = base_color      
            scatter_color = base_color  
            
        
            raincloud_fig.add_trace(go.Violin(
                y=data.values,
                x0=month_name,
                name=month_name,
                side='positive',
                orientation='v',
                points=False,
                fillcolor=violin_color,
                opacity=0.3,
                line_color=violin_color,
                line_width=1,
                width=0.8,
                showlegend=False
            ))
            
            
            raincloud_fig.add_trace(go.Box(
                y=data.values,
                x0=month_name,
                name=month_name, 
                boxpoints=False,
                marker_color=box_color,
                line_color=box_color,
                line_width=1,
                fillcolor=box_color,
                opacity=0.7,
                showlegend=False,
                orientation='v'
            ))
            
      
            median_value = np.median(data.values)
            raincloud_fig.add_trace(go.Scatter(
                x=[month_name, month_name],
                y=[median_value, median_value],
                mode='lines',
                line=dict(color='grey', width=2),
                showlegend=False
            ))
            
            jitter_x = np.random.normal(0, 0.05, len(data.values))
            raincloud_fig.add_trace(go.Scatter(
                y=data.values,
                x=[month_name] * len(data.values),
                mode='markers',
                name=month_name,
                marker=dict(
                    color=scatter_color,
                    size=3,
                    opacity=0.6
                ),
                showlegend=False
            ))

  
        raincloud_fig.update_layout(
            title={
            'text': f'{city}{year}年月度温度分布',
            'font': {'size': 10, 'color': 'black'}
        },
        yaxis={
            'title': {'text': '温度', 'font': {'size': 9, 'color': 'black'}}, 
            'tickfont': {'size': 9, 'color': 'black'},
            'showgrid': True, 
            'gridcolor': 'rgba(255, 255, 255, 0.2)',  
            'griddash': 'dash',  
            'gridwidth': 1,      
            'showline': True,   
            'linecolor': 'grey',  
            'linewidth': 1,   
            'mirror': False,    
            'zeroline': False, 
            'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
        },
        xaxis={
            'title': {'text': '月份', 'font': {'size': 9, 'color': 'black'}},  
            'tickfont': {'size': 9, 'color': 'black'},
            'tickangle': -45,  
            'showgrid': False,  
            'showline': True,   
            'linecolor': 'grey',  
            'linewidth': 1,   
            'mirror': False,   
            'zeroline': False,  
            'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
        },
        legend={'font': {'size': 9, 'color': 'white'}},
        margin=dict(l=20, r=20, t=20, b=20),  
        height=400, 
        width=400,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='black')
        )


     
        radial_fig = go.Figure()

        monthly_avg = df.groupby('month')['t_mean'].mean().reset_index()

    
        season_colors = {
            '春': '#197d59',  
            '夏': '#89b86e',  
            '秋': '#e0caa3',  
            '冬': '#9DC7DD'    
        }


        month_to_season = {
            1: '冬', 2: '冬', 3: '春', 4: '春', 5: '春',
            6: '夏', 7: '夏', 8: '夏', 9: '秋', 10: '秋', 11: '秋', 12: '冬'
        }

   
        month_names = ['一月', '二月', '三月', '四月', '五月', '六月', 
                    '七月', '八月', '九月', '十月', '十一月', '十二月']

     
        base_radius = monthly_avg['t_mean'].max() * 1.2 

   
        for i, row in monthly_avg.iterrows():
            month = row['month']
            season = month_to_season[month]
            
         
            radial_fig.add_trace(go.Barpolar(
                r=[row['t_mean']], 
                theta=[i * 30],  
                width=[25],  
                base=[base_radius],  
                marker_color=season_colors[season],
                marker_line_color=season_colors[season],
                marker_line_width=1.5,
                name=month_names[i],
                hovertemplate=f'月份: {month_names[i]}<br>平均温度: {row["t_mean"]:.1f}°C<br>季节: {season}<extra></extra>',
                showlegend=False
            ))

     
        radial_fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, base_radius + monthly_avg['t_mean'].max() * 1.1],  
                tickfont={'size': 9, 'color': 'black'},
                    gridcolor='rgba(255, 255, 255, 0.3)',
                    gridwidth=0.1,
                    linecolor='grey',
                    linewidth=0.01,
                    showline=False,
                    ticks='outside' , 
                    showgrid=True,
                    nticks=0
                ),
                angularaxis=dict(
                tickmode='array',
                    tickvals=list(range(0, 360, 30)),  
                    ticktext=month_names, 
                    tickfont={'size': 9, 'color': 'black'},
                    rotation=0,
                    direction='clockwise',
                    tickangle=0, 
                    showline=True,
                    linecolor='grey',
                    linewidth=0.01,
                    showgrid=False
                ),
                bgcolor='rgba(240, 240, 240, 0.1)'
            ),
            title={
                'text': f'{city}{year}年月度平均温度变化',
                'font': {'size': 10, 'color': 'black'},
                'y': 0.95
            },
            showlegend=True,
            legend=dict(
                font={'size': 9, 'color': 'black'},
                orientation='h',
                yanchor='bottom',
                y=1.05,
                xanchor='center',
                x=0.5
            ),
            margin=dict(l=30, r=20, t=20, b=20),
            width=330,
            height=330,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black'),  
        
        )


    
        season_stats = df.groupby('season', observed=False).agg({
        't_max': 'mean',
        't_min': 'mean', 
        't_mean': 'mean'
    }).reset_index()


        season_order = ['春', '夏', '秋', '冬']
        season_stats['season'] = pd.Categorical(season_stats['season'], categories=season_order, ordered=True)
        season_stats = season_stats.sort_values('season')

        season_bar_fig = go.Figure()

     
        season_bar_fig.add_trace(go.Bar(
            name='平均最高温',
            x=season_stats['season'],
            y=season_stats['t_max'],
            marker_color='#8BCF8B',
            hovertemplate='季节: %{x}<br>平均最高温: %{y:.1f}°C<extra></extra>'
        ))


        season_bar_fig.add_trace(go.Bar(
            name='平均温度',
            x=season_stats['season'],
            y=season_stats['t_mean'],
            marker_color='#248c67',
            hovertemplate='季节: %{x}<br>平均温度: %{y:.1f}°C<extra></extra>'
        ))

        
        season_bar_fig.add_trace(go.Bar(
            name='平均最低温',
            x=season_stats['season'],
            y=season_stats['t_min'],
            marker_color='#6FC8CA',
            hovertemplate='季节: %{x}<br>平均最低温: %{y:.1f}°C<extra></extra>'
        ))

        season_bar_fig.update_layout(
            title={
                'text': f'{city}{year}年各季节温度统计',
            'font': {'size': 10, 'color': 'black'}
            },
            xaxis_title='季节',
            yaxis_title='温度 (°C)',
            barmode='group',

            legend=dict(
                orientation="v",  
                yanchor="middle",  
                y=0.5,  
                xanchor="left", 
                x=1.02,  
                font={'size': 9, 'color': 'black'}  
            ),
            margin=dict(l=20, r=90, t=25, b=25), 
            height=390,
            width=405,
     
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
     
            xaxis=dict(
                title_font=dict(size=9, color='black'), 
            tickfont=dict(size=9, color='black'),   
                showline=True,
                linecolor='grey',
                linewidth=1,
                mirror=False,
                showgrid=False, 
                gridcolor='rgba(255, 255, 255, 0.2)',
                zerolinecolor='rgba(255, 255, 255, 0.5)'
            ),
            yaxis=dict(
                title_font=dict(size=9, color='black'), 
            tickfont=dict(size=9, color='black'),  
                showline=True,
                linecolor='grey',
                linewidth=1,
                mirror=False,
                showgrid=True, 
                gridcolor='rgba(255, 255, 255, 0.2)', 
                gridwidth=1,
                griddash='dash', 
                zerolinecolor='rgba(255, 255, 255, 0.5)'
            ),
            font=dict(color='black') 
        )


    
        

        temp_min = df['t_mean'].min()
        temp_max = df['t_mean'].max()


        temp_bins = []
        labels = []

        if temp_min < 0:
            temp_bins.extend([temp_min-1, 0])
            labels.append('极寒(<0℃)')
        if any((df['t_mean'] >= 0) & (df['t_mean'] < 10)):
            temp_bins.extend([0, 10])
            labels.append('低温(0~10℃)')
        if any((df['t_mean'] >= 10) & (df['t_mean'] < 20)):
            temp_bins.extend([10, 20])
            labels.append('温和(10~20℃)')
        if any((df['t_mean'] >= 20) & (df['t_mean'] < 30)):
            temp_bins.extend([20, 30])
            labels.append('温暖(20~30℃)')
        if any(df['t_mean'] >= 30):
            temp_bins.extend([30, temp_max+1])
            labels.append('炎热(>30℃)')


        temp_bins = sorted(set(temp_bins))

        df['temp_range'] = pd.cut(
            df['t_mean'],
            bins=temp_bins,
            labels=labels,
            include_lowest=True
        )


        def get_precip_type(row):
            if row['precip'] == 0:
                return '无降水'
            elif row['snow'] > 0:
                return '降雪'
            else:
                return '降雨'

        df['precip_type'] = df.apply(get_precip_type, axis=1)


        month_cn = ['一月', '二月', '三月', '四月', '五月', '六月', 
                    '七月', '八月', '九月', '十月', '十一月', '十二月']
        df['month_cn'] = df['month'].apply(lambda x: month_cn[x-1])


        
        sankey_counts = df.groupby(['season', 'month_cn', 'temp_range', 'precip_type'], observed=False).size().reset_index(name='count')

     
        nodes = []
        node_names = []

      
        link_color_maps = {
      
            '季节→月度': {
                '春': 'rgba(148, 196, 125, 0.6)',  
                '夏': 'rgba(114, 190, 183, 0.6)',   
                '秋': 'rgba(30, 135, 98, 0.6)',  
                '冬': 'rgba(24, 76, 137, 0.6)'   
            },
      
            '月度→温度区间': {
                '一月': 'rgba(197, 194, 123, 0.6)', 
                '二月': 'rgba(171, 215, 223, 0.6)',
                '三月': 'rgba(124, 196, 172, 0.6)', 
                '四月': 'rgba(169, 217, 187, 0.6)',
                '五月': 'rgba(144, 180, 207, 0.6)',
                '六月': 'rgba(51, 123, 172, 0.6)', 
                '七月': 'rgba(79, 177, 178, 0.6)',
                '八月': 'rgba(210, 231, 242, 0.6)',
                '九月': 'rgba(166, 206, 227, 0.6)', 
                '十月': 'rgba(178, 216, 180, 0.6)',
                '十一月': 'rgba(125, 202, 124, 0.6)',
                '十二月': 'rgba(101, 146, 188, 0.6)'
            },
         
            '温度区间→降水类型': {
                '极寒(<0℃)': 'rgba(115, 161, 205, 0.6)', 
                '低温(0~10℃)': 'rgba(174, 198, 164, 0.6)',
                '温和(10~20℃)': 'rgba(43, 136, 200, 0.6)',
                '温暖(20~30℃)': 'rgba(104, 192, 200, 0.6)',
                '炎热(>30℃)': 'rgba(215, 234, 205, 0.6)'  
            }
        }

   
        seasons_order = ['春', '夏', '秋', '冬']
        for season in seasons_order:
            if season in sankey_counts['season'].unique():
                nodes.append({'name': season, 'level': '季节'})
                node_names.append(season)

  
        month_cn = ['一月', '二月', '三月', '四月', '五月', '六月', '七月', '八月', '九月', '十月', '十一月', '十二月']
        for month in month_cn:
            if month in sankey_counts['month_cn'].unique():
                nodes.append({'name': month, 'level': '月度'})
                node_names.append(month)

   
        temp_order = ['极寒(<0℃)', '低温(0~10℃)', '温和(10~20℃)', '温暖(20~30℃)', '炎热(>30℃)']
        for temp in temp_order:
            if temp in sankey_counts['temp_range'].unique():
                nodes.append({'name': temp, 'level': '温度区间'})
                node_names.append(temp)

    
        precip_order = ['无降水', '降雨', '降雪']
        for precip in precip_order:
            if precip in sankey_counts['precip_type'].unique():
                nodes.append({'name': precip, 'level': '降水类型'})
                node_names.append(precip)

       
        node_dict = {name: i for i, name in enumerate(node_names)}

     
        links = []

    
    
        season_month = sankey_counts.groupby(['season', 'month_cn'], observed=False)['count'].sum().reset_index()
        for _, row in season_month.iterrows():
            upper_node = row['season'] 
            links.append({
                'source': node_dict[upper_node],       
                'target': node_dict[row['month_cn']],  
                'value': row['count'],                 
                'label': f'{upper_node}→{row["month_cn"]}',  
                'color': link_color_maps['季节→月度'][upper_node]  
            })

   
        month_temp = sankey_counts.groupby(['month_cn', 'temp_range'], observed=False)['count'].sum().reset_index()
        for _, row in month_temp.iterrows():
            upper_node = row['month_cn']  
            links.append({
                'source': node_dict[upper_node],       
                'target': node_dict[row['temp_range']],
                'value': row['count'],
                'label': f'{upper_node}→{row["temp_range"]}',
                'color': link_color_maps['月度→温度区间'][upper_node]  
            })

      
    
        temp_precip = sankey_counts.groupby(['temp_range', 'precip_type'], observed=False)['count'].sum().reset_index()
        for _, row in temp_precip.iterrows():
            upper_node = row['temp_range']  
            links.append({
                'source': node_dict[upper_node],       
                'target': node_dict[row['precip_type']],
                'value': row['count'],
                'label': f'{upper_node}→{row["precip_type"]}',
                'color': link_color_maps['温度区间→降水类型'][upper_node]  
            })

      
        level_colors = {
            '季节': 'grey',   
            '月度': 'grey',   
            '温度区间': 'grey', 
            '降水类型': 'grey'
        }
        node_colors = [level_colors[node['level']] for node in nodes]

     
        node_x = []
        node_y = []
        level_groups = {}
        for i, node in enumerate(nodes):
            level = node['level']
            if level not in level_groups:
                level_groups[level] = []
            level_groups[level].append(i)

     
        x_positions = {'季节': 0, '月度': 0.15, '温度区间': 0.3, '降水类型': 0.45}
        fixed_y = 0.8 
      
        for level, indices in level_groups.items():
            n_nodes = len(indices)
            y_positions = []
            if n_nodes == 1:
                y_positions = [0.5] 
            else:
               
                total_height = 0.8  
                node_spacing = total_height / (n_nodes + 1)  
                y_positions = [node_spacing * (j + 1) for j in range(n_nodes)]
            for j, idx in enumerate(indices):
                node_x.append(x_positions[level])
                node_y.append(y_positions[j])

        if len(links) > 0:
            sankey_fig = go.Figure(data=[go.Sankey(
                arrangement='fixed',
                node=dict(
                    pad=0,
                    thickness=2,
                    line=dict(color='white', width=0.1),
                    label=node_names,
                    color=node_colors,
                    x=node_x,
                    y=node_y,
                    hovertemplate='%{label}<br>层级：%{customdata}<extra></extra>',
                    customdata=[node['level'] for node in nodes]
                ),
                link=dict(
                    source=[link['source'] for link in links],
                    target=[link['target'] for link in links],
                    value=[link['value'] for link in links],
                    color=[link['color'] for link in links],
                    hovertemplate='%{customdata}<br>天数：%{value}<extra></extra>',
                    customdata=[link['label'] for link in links]
                )
            )])

           
            sankey_fig.update_layout(
                title={
                    'text': f'{city}{year}年温度-降水流转变化',
                    'font': {'size': 10, 'color': 'black'},
                    'y': 0.95
                },
                font={'size': 10, 'color': 'black'},
                width=800,
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=20, r=20, t=60, b=20),
             
    updatemenus=[{
    'type': 'buttons',
        'showactive': False,
        'x': 0.02,
        'xanchor': 'left',
        'y': 0.98,
        'yanchor': 'top',
        'bgcolor': 'rgba(0, 0, 0, 0)',     
        'bordercolor': 'rgba(0, 0, 0, 0)', 
        'borderwidth': 1,
        'buttons': [{
            'label': '▷',  
            'method': 'animate',
            'args': [None, {
                'frame': {'duration': 500, 'redraw': True},
                'fromcurrent': True,
                'transition': {'duration': 300, 'easing': 'quadratic-in-out'}
            }]
        }]
    }]
            )
            
        
            frames = []
            
        
            index_to_node = {i: node for i, node in enumerate(nodes)}
            
         
            frames.append(go.Frame(data=[go.Sankey(
                node=dict(label=node_names, color=['grey' if node['level'] == '季节' else 'rgba(0,0,0,0.1)' for node in nodes]),
                link=dict(value=[0] * len(links), color=['rgba(0,0,0,0.1)' for _ in links])
            )], name="frame1"))
            
         
            frames.append(go.Frame(data=[go.Sankey(
                node=dict(label=node_names, color=['grey' if node['level'] in ['季节', '月度'] else 'rgba(0,0,0,0.1)' for node in nodes]),
                link=dict(
                    value=[link['value'] if index_to_node[link['source']]['level'] == '季节' else 0 for link in links],
                    color=[link['color'] if index_to_node[link['source']]['level'] == '季节' else 'rgba(0,0,0,0.1)' for link in links]
                )
            )], name="frame2"))
            
       
            frames.append(go.Frame(data=[go.Sankey(
                node=dict(label=node_names, color=['grey' if node['level'] in ['季节', '月度', '温度区间'] else 'rgba(0,0,0,0.1)' for node in nodes]),
                link=dict(
                    value=[link['value'] if index_to_node[link['source']]['level'] == '月度' else 
                        (link['value'] if index_to_node[link['source']]['level'] == '季节' else 0) for link in links],
                    color=[link['color'] if index_to_node[link['source']]['level'] == '月度' else 
                        (link['color'] if index_to_node[link['source']]['level'] == '季节' else 'rgba(0,0,0,0.1)') for link in links]
                )
            )], name="frame3"))
            
        
            frames.append(go.Frame(data=[go.Sankey(
                node=dict(label=node_names, color=node_colors),
                link=dict(value=[link['value'] for link in links], color=[link['color'] for link in links])
            )], name="frame4"))
            
            sankey_fig.frames = frames

        else:
         
            sankey_fig = go.Figure()
            sankey_fig.update_layout(
                title={'text': '无足够数据生成桑基图'},
                width=800,
                height=400,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white')
            )



  
        hist_fig = go.Figure()

     
        precip_bins = [0, 0.1, 2.5, 7.6, 15, 30, 50, 100, float('inf')]
        precip_labels = ['无降水', '微量', '小雨', '中雨', '大雨', '暴雨', '大暴雨', '特大暴雨']
        precip_colors = ['#F0F0F0', '#D6EAF8', '#85C1E9', '#3498DB', '#2E86C1', '#1B4F72', '#1A5276', '#154360']

        df['precip_level'] = pd.cut(df['precip'], bins=precip_bins, labels=precip_labels, include_lowest=True)

     
        precip_counts = df['precip_level'].value_counts().reindex(precip_labels, fill_value=0)

        hist_fig.add_trace(go.Bar(
            x=precip_labels,
            y=precip_counts.values,
            marker_color=precip_colors,
            hovertemplate='降水级别: %{x}<br>发生频次: %{y}天<extra></extra>'
        ))

        hist_fig.update_layout(
            title={
                'text': f'{city}{year}年降水强度分布',
                'font': {'size': 10, 'color': 'black'}
            },
            xaxis_title='降水强度级别',
            yaxis_title='发生频次（天）',
            xaxis={'tickangle': -45, 'tickfont': {'size': 9, 'color': 'black'},'title_font': {'size': 9, 'color': 'black'}},
            yaxis={'tickfont': {'size': 9, 'color': 'black'},'title_font': {'size': 9, 'color': 'black'}},
            margin=dict(l=50, r=20, t=50, b=50),
            height=360,
            width=400,
        plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black')  
        )


        wind_rose_precip_fig = go.Figure()

        wind_bins = [0, 5, 10, 15, 20, 25, 30, float('inf')]
        wind_labels = ['0-5m/s', '5-10m/s', '10-15m/s', '15-20m/s', '20-25m/s', '25-30m/s', '>30m/s']
        df['wind_range'] = pd.cut(df['wind_max'], bins=wind_bins, labels=wind_labels, include_lowest=True)

     
        wind_precip_avg = df.groupby('wind_range', observed=False)['precip'].mean().reset_index()

  
        wind_colors = ['#D5E8F1', '#ABD7DF', '#CAEBE7', '#A9D9BB', '#90B4CF', '#337BAC', '#4FB1B2']

        wind_rose_precip_fig.add_trace(go.Barpolar(
            r=wind_precip_avg['precip'],
            theta=[0, 45, 90, 135, 180, 225, 270, 315],
            width=[45] * len(wind_precip_avg),
            marker_color=wind_colors[:len(wind_precip_avg)],
            marker_line_color=wind_colors[:len(wind_precip_avg)],
            marker_line_width=1,
            hovertemplate='风速: %{customdata}<br>平均降水: %{r:.1f}mm<extra></extra>',
            customdata=wind_precip_avg['wind_range']
        ))

        wind_rose_precip_fig.update_layout(
            title={
                'text': '不同风速下的平均降水量',
                'font': {'size': 10, 'color': 'black'},
                'y': 0.95
            },
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max(wind_precip_avg['precip']) * 1.2],
                    tickfont={'size': 8, 'color': 'black'}
                ),
                angularaxis=dict(
                    tickmode='array',
                    tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                    ticktext=['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'],
                    tickfont={'size': 8, 'color': 'black'}
                )
            ),
            showlegend=False,
            margin=dict(l=15, r=15, t=15, b=15),
            height=180,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black') 
        )

    
        wind_rose_season_fig = go.Figure()

     
        season_precip_avg = df.groupby('season')['precip'].mean().reset_index()

   
        season_order = ['春', '夏', '秋', '冬']
        season_colors = {'春': '#01844F', '夏': '#C2BDDB', '秋': '#367D80', '冬': '#7195C5'}

        season_precip_avg['season'] = pd.Categorical(season_precip_avg['season'], 
                                                categories=season_order, ordered=True)
        season_precip_avg = season_precip_avg.sort_values('season')

        wind_rose_season_fig.add_trace(go.Barpolar(
            r=season_precip_avg['precip'],
            theta=[0, 90, 180, 270],
            width=[90] * len(season_precip_avg),
            marker_color=[season_colors[s] for s in season_precip_avg['season']],
            marker_line_color=[season_colors[s] for s in season_precip_avg['season']],
            marker_line_width=1,
            hovertemplate='季节: %{customdata}<br>平均降水: %{r:.1f}mm<extra></extra>',
            customdata=season_precip_avg['season']
        ))

        wind_rose_season_fig.update_layout(
            title={
                'text': '不同季节下的平均降水量',
                'font': {'size': 10, 'color': 'black'},
                'y': 0.95
            },
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max(season_precip_avg['precip']) * 1.2],
                    tickfont={'size': 8, 'color': 'black'}
                ),
                angularaxis=dict(
                    tickmode='array',
                    tickvals=[0, 90, 180, 270],
                    ticktext=['春', '夏', '秋', '冬'],
                    tickfont={'size': 8, 'color': 'black'}
                )
            ),
            showlegend=False,
            margin=dict(l=15, r=15, t=15, b=15),
            height=180,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black')  
        )








      
        temp_precip_heatmap = go.Figure()

    
        temp_bins = np.arange(df['t_mean'].min() - 5, df['t_mean'].max() + 5, 5)
        temp_labels = [f'{int(temp_bins[i])}~{int(temp_bins[i+1])}°C' for i in range(len(temp_bins)-1)]
        df['temp_range'] = pd.cut(df['t_mean'], bins=temp_bins, labels=temp_labels)


        precip_bins_heatmap = [0, 0.1, 2.5, 7.6, 15, 30, 50, 100, float('inf')]
        precip_labels_heatmap = ['无降水', '微量', '小雨', '中雨', '大雨', '暴雨', '大暴雨', '特大暴雨']
        df['precip_range'] = pd.cut(df['precip'], bins=precip_bins_heatmap, labels=precip_labels_heatmap, include_lowest=True)

        
        cross_table = pd.crosstab(df['temp_range'], df['precip_range'])

       
        custom_colorscale = [
            [0.0, '#F0F0F0'],    
            [0.125, '#D6EAF8'],  
            [0.25, '#85C1E9'],  
            [0.375, '#3498DB'], 
            [0.5, '#2E86C1'],   
            [0.625, '#1B4F72'], 
            [0.75, '#1A5276'],  
            [0.875, '#154360'],  
            [1.0, '#073173']     
        ]

        temp_precip_heatmap.add_trace(go.Heatmap(
            z=cross_table.values,
            x=cross_table.columns,
            y=cross_table.index,
            colorscale=custom_colorscale,
            hovertemplate='温度: %{y}<br>降水: %{x}<br>频次: %{z}天<extra></extra>',
            colorbar=dict(title='频次')
        ))

        temp_precip_heatmap.update_layout(
            title={
                'text': f'{city}{year}年温度-降水关系',
                'font': {'size': 10, 'color': 'black'}
            },
            xaxis_title='降水强度',
            yaxis_title='温度区间 (°C)',
            xaxis={'tickangle': -45, 'tickfont': {'size': 9, 'color': 'black'},
                'title_font': {'size': 9, 'color': 'black'}},
            yaxis={'tickfont': {'size': 9, 'color': 'black'},
                'title_font': {'size': 9, 'color': 'black'}},
            margin=dict(l=20, r=20, t=50, b=50),
            height=370,
        width=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black') 
        )

      
        contour_fig = go.Figure()

   
        temp_grid = np.linspace(df['t_mean'].min(), df['t_mean'].max(), 20)
        precip_grid = np.linspace(0, df['precip'].max(), 20)


        from scipy.stats import gaussian_kde

        if len(df) > 1:
            kde = gaussian_kde([df['t_mean'], df['precip']])
            X, Y = np.meshgrid(temp_grid, precip_grid)
            Z = kde([X.ravel(), Y.ravel()]).reshape(X.shape)
            
         
            
            custom_colorscale = [
                [0.0, '#e6f5ff'],   
                [0.2, '#99d6ff'],    
                [0.4, '#4db8ff'],   
                [0.6, '#0099ff'],   
                [0.8, '#0066cc'],   
                [1.0, '#004c99']  
            ]
            
            contour_fig.add_trace(go.Contour(
                z=Z,
                x=temp_grid,
                y=precip_grid,
                colorscale=custom_colorscale,  
                contours=dict(
                    coloring='heatmap',
                    showlabels=True,
                    labelfont=dict(size=8, color='black')
                
                ),
                hovertemplate='温度: %{x:.1f}°C<br>降水: %{y:.1f}mm<br>密度: %{z:.3f}<extra></extra>'
            
            ))
            
            contour_fig.add_trace(go.Scatter(
                x=df['t_mean'],
                y=df['precip'],
                mode='markers',
                marker=dict(
                    size=4, 
                    color='rgba(255, 255, 255, 0.5)', 
                    line=dict(
                        width=1, 
                        color='rgba(0, 0, 0, 0.3)' 
                    )
                ),
                name='数据点',
                hovertemplate='温度: %{x:.1f}°C<br>降水: %{y:.1f}mm<extra></extra>'
            ))

        contour_fig.update_layout(
        title={
                'text': f'{city}{year}年温度-降水分布等值线图',
                'font': {'size': 10, 'color': 'black'}
            },
            xaxis_title='温度 (°C)',
            yaxis_title='降水量 (mm)',
            xaxis={
                'tickfont': {'size': 9, 'color': 'black'},
                'title_font': {'size': 9, 'color': 'black'},
                'gridcolor': 'rgba(255, 255, 255, 0.2)',
                'linecolor': 'grey',
                'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
            
            },
            yaxis={
                'tickfont': {'size': 9, 'color': 'black'},
                'title_font': {'size': 9, 'color': 'black'},
                'gridcolor': 'rgba(255, 255, 255, 0.2)',
                'linecolor': 'grey',
                'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
            
            },
        margin=dict(l=20, r=50, t=50, b=50),
            height=370,
            width=410,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black')  
        
        )

    




        ridge_fig = go.Figure()

    
        month_colors = [
            '#01844F', '#D0D8EB', '#C2BDDB', '#04579B', '#3492B2', 
            '#6FCBCA', '#4DBBD6', '#228f69', '#5BB85B', '#92C2A6',
            '#7195C5', '#414985'
        ]

        for month in range(1, 13):
            month_data = df[df['month'] == month]['precip']
            if len(month_data) > 0:
                ridge_fig.add_trace(go.Violin(
                    x=month_data,
                    y0=month_names[month-1],
                    name=month_names[month-1],
                    orientation='h',
                    side='both',
                    points=False,
                    fillcolor=month_colors[month-1],  
                    line_color=month_colors[month-1], 
                    opacity=0.7,
                    width=0.8
                ))

        ridge_fig.update_layout(
        title={
                'text': f'{city}{year}年月度降水分布',
                'font': {'size': 10, 'color': 'black'}  
            },
            xaxis_title='降水量 (mm)',
            yaxis_title='月份',
            xaxis={
                'title_font': {'size': 9, 'color': 'black'},  
                'tickfont': {'size': 9, 'color': 'black'},   
                'gridcolor': 'rgba(255, 255, 255, 0.2)',
                'linecolor': 'grey',
                'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
            },
            yaxis={
                'title_font': {'size': 9, 'color': 'black'},  
                'tickfont': {'size': 9, 'color': 'black'},  
                'gridcolor': 'rgba(255, 255, 255, 0.2)',
                'linecolor': 'grey',
                'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
            },
            showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=20, r=20, t=50, b=50),
            height=360,
            font=dict(color='black') 
        )
            




        wind_fig = go.Figure()
        wind_fig.add_trace(go.Scatter(
            x=df['date'], 
            y=df['wind_max'], 
            mode='lines', 
            name='日最大风速',
            line=dict(color='#C2BDDB')  
        ))
        wind_fig.update_layout(
            title=f'{city}{year}年风速变化',
            title_font=dict(size=10),  
            xaxis_title='日期',
            yaxis_title='风速 (km/h)',
            xaxis_title_font=dict(size=9, color='black'),  
            yaxis_title_font=dict(size=9, color='black'),  
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(
                showline=True, 
                linecolor='grey',  
                showgrid=False,  
                tickfont=dict(color='black'),
                gridcolor='rgba(255, 255, 255, 0.2)',
                zerolinecolor='rgba(255, 255, 255, 0.5)'
            ),
            yaxis=dict(
                showline=True, 
                linecolor='grey', 
                gridcolor='rgba(255, 255, 255, 0.2)',  
                gridwidth=1,
                griddash='dash', 
                tickfont=dict(color='black'),
                zerolinecolor='rgba(255, 255, 255, 0.5)'
            ),
            margin=dict(l=20, r=40, t=30, b=20),
            font=dict(color='black')  
        )

     
        monthly_wind = df.groupby('month')['wind_max'].mean().reset_index()

      
        month_colors = [
            '#01844F', '#D0D8EB', '#C2BDDB', '#04579B', '#3492B2', 
            '#6FCBCA', '#4DBBD6', '#BCF4C5', '#5BB85B', '#92C2A6',
            '#7195C5', '#414985'
        ]

        wind_bar_fig = go.Figure()
        wind_bar_fig.add_trace(go.Bar(
            x=['一月', '二月', '三月', '四月', '五月', '六月', 
            '七月', '八月', '九月', '十月', '十一月', '十二月'],
            y=monthly_wind['wind_max'],
            marker_color=month_colors,  
            name='平均风速'
        ))

        wind_bar_fig.update_layout(
        title={'text': f'{city}{year}年月度平均风速', 'font': {'color': 'black'}},
            title_font=dict(size=10), 
            xaxis_title='月份',
            yaxis_title='平均风速 (km/h)',
            xaxis_title_font=dict(size=9, color='black'),  
            yaxis_title_font=dict(size=9, color='black'),  
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(
                showline=True, 
                linecolor='grey',  
                showgrid=False,  
                tickfont=dict(color='black'),
                gridcolor='rgba(255, 255, 255, 0.2)',
                zerolinecolor='rgba(255, 255, 255, 0.5)'
            ),
            yaxis=dict(
                showline=True,  
                linecolor='grey',  
                gridcolor='rgba(255, 255, 255, 0.2)', 
                gridwidth=1,
                griddash='dash',  
                tickfont=dict(color='black'),
                zerolinecolor='rgba(255, 255, 255, 0.5)'
            ),
            height=300, 
            margin=dict(l=20, r=20, t=20, b=50),
            font=dict(color='black')  
            
            
        )

        
    
        wind_temp_scatter_fig = go.Figure()

   
        wind_temp_scatter_fig.add_trace(go.Scatter(
            x=df['t_mean'],
            y=df['wind_max'],
            mode='markers',
            marker=dict(
                color=df['wind_dir'],  
                colorscale='Viridis',
                size=5,
                opacity=0.7,
                colorbar=dict(    title=dict(
                    text='风向 (°)',
                    font={'size': 9, 'color': 'black'}  
                ),thickness=15)
            ),
            name='数据点',
            hovertemplate='温度: %{x:.1f}°C<br>风速: %{y:.1f}m/s<br>风向: %{marker.color}°<extra></extra>'
        ))

   
        if len(df) > 1:
            z = np.polyfit(df['t_mean'], df['wind_max'], 1)
            p = np.poly1d(z)
            x_fit = np.linspace(df['t_mean'].min(), df['t_mean'].max(), 100)
            y_fit = p(x_fit)
            
         
            formula_text = f'斜率: {z[0]:.2f}'
            
            wind_temp_scatter_fig.add_trace(go.Scatter(
                x=x_fit,
                y=y_fit,
                mode='lines',
                line=dict(color="#283B52", width=2),
                name=formula_text, 
                hovertemplate='温度: %{x:.1f}°C<br>预测风速: %{y:.2f}m/s<extra></extra>'
            ))

        wind_temp_scatter_fig.update_layout(
            title={
                'text': f'{city}{year}年温度-风速关系',
                'font': {'size': 10, 'color': 'black'}
            },
            xaxis_title='平均温度 (°C)',
            yaxis_title='最大风速 (m/s)',
            xaxis={'title_font': {'size': 9, 'color': 'black'},'tickfont': {'size': 9, 'color': 'black'}},
            yaxis={'title_font': {'size': 9, 'color': 'black'},'tickfont': {'size': 9, 'color': 'black'}},
            legend={
                'font': {'size': 9, 'color': 'black'},
                'yanchor': "top",
                'y': 0.99,
                'xanchor': "left",
                'x': 0.01
            },
            margin=dict(l=10, r=40, t=30, b=10),
            height=330, 
            width=410,
        plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black')  
        )



        wind_vector_fig = go.Figure()

      
        wind_speeds = df['wind_max']
        wind_directions = df['wind_dir']

       
        wind_colorscale = [
            [0.0, '#440154'],  
            [0.2, '#3b528b'],  
            [0.4, '#21918c'],  
            [0.6, '#5ec962'],  
            [0.8, '#fde725'],  
            [1.0, '#ff0000']   
        ]

     
        max_wind_speed = wind_speeds.max()
        radial_ticks = np.linspace(0, max_wind_speed, 6)
        angular_ticks = np.arange(0, 360, 45)  

     
        for r in radial_ticks:
            wind_vector_fig.add_trace(go.Scatterpolar(
                r=[r] * 361,  
                theta=np.arange(0, 361, 1),
                mode='lines',
                line=dict(color='rgba(255, 255, 255, 0.3)', width=0.5, dash='dot'),  
                hoverinfo='skip'
            ))

     
        for i in range(len(wind_speeds)):
         
            if i % 1 == 0: 
                wind_vector_fig.add_trace(go.Scatterpolar(
                    r=[wind_speeds[i]],
                    theta=[wind_directions[i]],
                    mode='markers',
                    marker=dict(
                        symbol='arrow',
                        size=5 + wind_speeds[i] * 0.3,  
                        color=wind_speeds[i],
                        colorscale=wind_colorscale,
                        cmin=wind_speeds.min(),
                        cmax=wind_speeds.max(),
                        angle=wind_directions[i] - 90, 
                        line=dict(width=0.01, color='white')
                    ),
                    name=df['date'].iloc[i].strftime('%Y-%m-%d'),
                    hovertemplate=(
                        f'日期: {df["date"].iloc[i].strftime("%Y-%m-%d")}<br>'
                        f'风速: {wind_speeds[i]:.1f}m/s<br>'
                        f'风向: {wind_directions[i]:.1f}°'
                        '<extra></extra>'
                    ),
                    showlegend=False
                ))

        wind_vector_fig.add_trace(go.Scatterpolar(
            r=[0],
            theta=[0],
            mode='markers',
            marker=dict(
                color=[max_wind_speed],
                colorscale=wind_colorscale,
                cmin=wind_speeds.min(),
                cmax=wind_speeds.max(),
                showscale=True,
                colorbar=dict(
                    title=dict(
                        text='风速 (m/s)',  
                        font={'size': 7, 'color': 'black'} 
                    ),
                    thickness=15,
                    len=0.5,
                    yanchor='middle',
                    y=0.5
                )
            ),
            showlegend=False,
            hoverinfo='skip'
        ))

      
        wind_vector_fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max_wind_speed * 1.2],
                    tickvals=radial_ticks,
                    tickfont=dict(size=9, color='black'),
                    angle=90,
                    ticksuffix='m/s',
                    showline=True,
                    linecolor='grey'
                ),
                angularaxis=dict(
                    rotation=90,  
                    direction='clockwise',
                    tickmode='array',
                    tickvals=angular_ticks,  
                    ticktext=[f'{t}°' for t in angular_ticks],  
                    tickfont=dict(size=10, color='black'),
                    showline=True,
                    linecolor='grey'
                ),
                bgcolor='rgba(240, 240, 240, 0.1)'
            ),
            title={
                'text': f'{city}{year}年风玫瑰图（箭头方向=风向，大小/颜色=风速）',
                'font': {'size': 10, 'color': 'black'},
                'y': 0.98
            },
            showlegend=False,
            margin=dict(l=35, r=20, t=40, b=20),
        height=370,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black')  
        )

      
        season_wind_avg = df.groupby('season')['wind_max'].mean().reset_index()

        season_order = ['春', '夏', '秋', '冬']
        season_colors = {
            '春': '#3D9F3C',  
            '夏': '#9ED178',   
            '秋': '#367DB0',   
            '冬': '#9DC7DD'    
        }

        season_wind_avg['season'] = pd.Categorical(season_wind_avg['season'], 
                                                categories=season_order, ordered=True)
        season_wind_avg = season_wind_avg.sort_values('season')

        season_wind_bar_fig = go.Figure()

        season_wind_bar_fig.add_trace(go.Bar(
            y=season_wind_avg['season'],
            x=season_wind_avg['wind_max'],
            orientation='h',
            marker_color=[season_colors[s] for s in season_wind_avg['season']],
            hovertemplate='季节: %{y}<br>平均风速: %{x:.1f}m/s<extra></extra>'
        ))

        season_wind_bar_fig.update_layout(
        title={
                'text': f'{city}{year}年各季节平均风速',
                'font': {'size': 10, 'color': 'black'}
            },
            xaxis_title='平均风速 (m/s)',
            yaxis_title='季节',
            xaxis={
                'tickfont': {'size': 9, 'color': 'black'},
                'title_font': {'size': 9, 'color': 'black'},
                'showgrid': True,
                'gridcolor': 'rgba(255, 255, 255, 0.2)',
                'gridwidth': 1,
                'linecolor': 'grey',
                'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
            },
            yaxis={
                'tickfont': {'size': 9, 'color': 'black'},
                'title_font': {'size': 9, 'color': 'black'},
                'showgrid': False,
                'linecolor': 'grey',
                'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
            },
            margin=dict(l=20, r=5, t=20, b=5),
            height=180,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black')  
        )

        wind_3d_fig = go.Figure()

      
        sample_df = df.sample(min(500, len(df)), random_state=42) if len(df) > 500 else df

        wind_3d_fig.add_trace(go.Scatter3d(
            x=sample_df['t_mean'],
            y=sample_df['precip'],
            z=sample_df['wind_max'],
            mode='markers',
            marker=dict(
                size=1.5,
                color=sample_df['wind_max'],
                colorscale='Viridis',
                opacity=0.5,
                colorbar=dict(
                    title=dict(
                        text='风速 (m/s)',  
                        font={'size': 7, 'color': 'black'}  
                    ),
                    thickness=15
                )  
            ),
            hovertemplate='温度: %{x:.1f}°C<br>降水: %{y:.1f}mm<br>风速: %{z:.1f}m/s<extra></extra>'
        ))

        wind_3d_fig.update_layout(
            title={
                'text': f'{city}{year}年温度-降水-风速关系',
                'font': {'size': 10, 'color': 'black'},
                'y': 0.98,  
            },
            scene=dict(
                xaxis_title='温度 (°C)',
                yaxis_title='降水量 (mm)',
                zaxis_title='风速 (m/s)',
            
            xaxis={'title_font': {'size': 9, 'color': 'black'},'tickfont': {'size': 9, 'color': 'black'}},
                yaxis={'title_font': {'size': 9, 'color': 'black'},'tickfont': {'size': 9, 'color': 'black'}},
                zaxis={'title_font': {'size': 9, 'color': 'black'},'tickfont': {'size': 9, 'color': 'black'}}
            ),
            margin=dict(l=10, r=10, t=10, b=10),
            height=360,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='black') 
            
        )
      
        precip_wind_ridge_fig = go.Figure()

   
        wind_bins = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, float('inf')]
        wind_labels = ['0-5', '5-10', '10-15', '15-20', '20-25', '25-30', '30-35', '35-40', '40-45', '45-50', '>50']
        df['wind_range'] = pd.cut(df['wind_max'], bins=wind_bins, labels=wind_labels, include_lowest=True)

       
        precip_wind_df = df[df['precip'] > 0]

        if len(precip_wind_df) > 0:
           
            
            wind_groups = precip_wind_df.groupby('wind_range', observed=False)
           
            colors = [
                '#440154', '#482878', '#3e4989', '#31688e', '#26828e',
                '#1f9e89', '#35b779', '#6ece58', '#b5de2b', '#fde725'
            ]
            
         
            for i, (wind_range, group_data) in enumerate(wind_groups):
                if len(group_data) > 5:  
                
                    precip_data = group_data['precip'].values
                    if len(precip_data) > 1:
                        kde = gaussian_kde(precip_data)
                        x_range = np.linspace(0, precip_data.max() * 1.2, 100)
                        y_density = kde(x_range)
                        
                       
                        offset = i * 0.8  
                        precip_wind_ridge_fig.add_trace(go.Scatter(
                            x=x_range,
                            y=y_density + offset,
                            mode='lines',
                            fill='tozeroy',
                            name=f'{wind_range} m/s',
                            line=dict(width=2, color=colors[i % len(colors)]),
                            fillcolor=f'rgba{tuple(int(colors[i % len(colors)][j:j+2], 16) for j in (1, 3, 5)) + (0.3,)}',
                            hovertemplate=f'风速区间: {wind_range} m/s<br>降水量: %{{x:.1f}}mm<br>密度: %{{y:.3f}}<extra></extra>'

                        ))
                        
                     
                        precip_wind_ridge_fig.add_trace(go.Scatter(
                            x=[0],
                            y=[offset+0.1],
                            mode='text',
                            text=f'{wind_range} m/s',
                            textposition='middle right',
                            showlegend=False,
                            hoverinfo='skip'
                        ))

       
        if len(precip_wind_ridge_fig.data) == 0:
            precip_wind_ridge_fig.add_trace(go.Scatter(x=[], y=[], mode='markers'))

        precip_wind_ridge_fig.update_layout(
        title={
                'text': f'{city}{year}年不同风速区间的降水分布',
                'font': {'size': 10, 'color': 'black'},
                'y': 0.98,
            },
            xaxis_title='降水量 (mm)',
            yaxis_title='密度分布',
            xaxis={
                'tickfont': {'size': 9, 'color': 'black'},
                'title_font': {'size': 9, 'color': 'black'},
                'range': [0, precip_wind_df['precip'].max() * 1.1] if len(precip_wind_df) > 0 else [0, 1],
                'showgrid': True,
                'gridcolor': 'rgba(255, 255, 255, 0.2)',
                'linecolor': 'grey',
                'zerolinecolor': 'rgba(255, 255, 255, 0.5)'
            },
            yaxis={
                'tickfont': {'size': 9, 'color': 'black'},
                'title_font': {'size': 9, 'color': 'black'},
                'showgrid': False,
                'showticklabels': False,
                'zeroline': False,
                'linecolor': 'grey'
            },
            margin=dict(l=20, r=30, t=70, b=40),
            height=390,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            showlegend=True,
            legend=dict(
                font={'size': 9, 'color': 'black'},
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='center',
                x=0.5
            ),
            font=dict(color='black')  
        )
            
    
        table = dash_table.DataTable(
            id='table',
            columns=[{"name": i, "id": i} for i in df.columns],
            data=df.to_dict('records'),
            page_size=20,
            style_table={'overflowX': 'auto'},
            filter_action="native",
            sort_action="native",
            style_cell={
                'textAlign': 'left',
                'minWidth': '100px', 'width': '100px', 'maxWidth': '180px',
                'overflow': 'hidden',
                'textOverflow': 'ellipsis',
            }
        )
  
        precip_anim_fig = create_precipitation_animation(df, day_offset, city, year)  

    #



        return (status, temp_fig, raincloud_fig, radial_fig, hist_fig, 
        wind_rose_precip_fig, wind_rose_season_fig, ridge_fig, 
        temp_precip_heatmap, contour_fig, wind_fig, wind_bar_fig, 
        table, sankey_fig, season_bar_fig, precip_anim_fig,wind_temp_scatter_fig, wind_vector_fig,season_wind_bar_fig,wind_3d_fig, precip_wind_ridge_fig,decomposition_fig)  # 新增返回值