# utils/data_fetcher.py
import requests
import time
import pandas as pd
from config import CITIES_DATA, OPEN_METEO_URL

# 数据缓存字典
weather_data_cache = {}

def fetch_weather_data(city_name, year=2024):
    """获取指定城市的天气数据（带缓存功能）"""
    cache_key = f"{city_name}_{year}"
    
    if cache_key in weather_data_cache:
        print(f"从缓存中获取{city_name}{year}年数据")
        return weather_data_cache[cache_key].copy()
    
    print(f"正在获取{city_name}市{year}年天气数据...")
    
    city = CITIES_DATA[city_name]
    params = {
        "latitude": city["lat"],
        "longitude": city["lng"],
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "temperature_2m_mean",
            "precipitation_sum",
            "rain_sum",
            "snowfall_sum",
            "wind_speed_10m_max",
            "wind_direction_10m_dominant"
        ],
        "timezone": "Asia/Shanghai"
    }
    
    for attempt in range(3):
        try:
            response = requests.get(OPEN_METEO_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            daily_data = data['daily']
            dates = pd.to_datetime(daily_data['time'])
            
            df = pd.DataFrame({
                'date': dates,
                't_max': daily_data['temperature_2m_max'],
                't_min': daily_data['temperature_2m_min'],
                't_mean': daily_data['temperature_2m_mean'],
                'precip': daily_data['precipitation_sum'],
                'rain': daily_data['rain_sum'],
                'snow': daily_data['snowfall_sum'],
                'wind_max': daily_data['wind_speed_10m_max'],
                'wind_dir': daily_data['wind_direction_10m_dominant']
            })
            
            df['city'] = city_name
            df['province'] = city['province']
            df['month'] = df['date'].dt.month
            df['month_name'] = df['date'].dt.month_name()
            df['day_of_year'] = df['date'].dt.dayofyear
            df['season'] = df['month'].apply(lambda x: '春' if 3<=x<=5 else ('夏' if 6<=x<=8 else ('秋' if 9<=x<=11 else '冬')))
            
            print(f"{city_name}数据获取成功！")
            weather_data_cache[cache_key] = df.copy()
            return df
            
        except requests.exceptions.RequestException as e:
            print(f"请求失败，尝试 {attempt + 1}/3: {e}")
            time.sleep(2)
        except KeyError as e:
            print(f"数据解析错误: {e}")
            return None
    
    print(f"{city_name}数据获取失败，请检查网络连接或稍后重试")
    return None

def preload_data():
    """预加载常用城市的数据"""
    common_cities = ["北京", "上海", "广州", "杭州", "南京", "成都", "武汉"]
    years = [2024, 2023]
    for city in common_cities:
        for year in years:
            fetch_weather_data(city, year)