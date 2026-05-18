
import dash
import dash_bootstrap_components as dbc
from layout import create_layout
from callbacks import register_callbacks
from utils.data_fetcher import preload_data

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.COSMO])
app.title = "中国城市气候数据分析平台"

app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;700&display=swap" rel="stylesheet">
        <link href="/assets/style.css" rel="stylesheet">
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''


app.layout = create_layout()


register_callbacks(app)



preload_data()

if __name__ == '__main__':
    app.run(debug=True, port=8050, threaded=True)