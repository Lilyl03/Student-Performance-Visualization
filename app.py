import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc


def load_data():
    local = os.path.join(os.path.dirname(__file__), "student_data.csv")
    if os.path.exists(local):
        return pd.read_csv(local)
    import kagglehub
    path = kagglehub.dataset_download("devansodariya/student-performance-data")
    return pd.read_csv(os.path.join(path, "student_data.csv"))


stud_perf = load_data()

stud_perf['failures_label'] = stud_perf['failures'].map(
    {0: '0 failures', 1: '1 failure', 2: '2 failures', 3: '3+ failures'})
failure_order = ['0 failures', '1 failure', '2 failures', '3+ failures']

studytime_labels = {1: '< 2h', 2: '2–5h', 3: '5–10h', 4: '> 10h'}
stud_perf['studytime_label'] = stud_perf['studytime'].map(studytime_labels)
study_order = ['< 2h', '2–5h', '5–10h', '> 10h']

medu_labels = {0: 'None', 1: 'Primary (4th)', 2: 'Primary (9th)',
               3: 'Secondary', 4: 'Higher Ed', 5: 'Unknown'}
stud_perf['Medu_label'] = stud_perf['Medu'].map(medu_labels)
medu_order = ['None', 'Primary (4th)', 'Primary (9th)', 'Secondary', 'Higher Ed']

goout_labels = {1: 'Very Low', 2: 'Low', 3: 'Medium', 4: 'High', 5: 'Very High'}
stud_perf['goout_label'] = stud_perf['goout'].map(goout_labels)
goout_order = ['Very Low', 'Low', 'Medium', 'High', 'Very High']


def make_scatter_plot(df):
    fig = px.scatter(
        df, x='G1', y='G3', color='G2',
        color_continuous_scale='Viridis',
        labels={'G1': 'First Period Grade', 'G3': 'Final Grade', 'G2': 'Second Period Grade'},
        title='Grade Progression: First Period vs Final Grade',
        opacity=0.7, trendline='ols'
    )
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=500)
    return fig


def make_correlation_plot(df):
    num_cols = df.select_dtypes(exclude='object').columns.tolist()
    corr_with_g3 = df[num_cols].corr()['G3'].drop('G3').sort_values()
    colors = ['#e74c3c' if v < 0 else '#2ecc71' for v in corr_with_g3.values]
    fig = go.Figure(go.Bar(x=corr_with_g3.values, y=corr_with_g3.index, orientation='h', marker_color=colors))
    fig.update_layout(title='Correlation with Final Grade', xaxis_title='Correlation Coefficient',
                      yaxis_title='Variables', plot_bgcolor='white', paper_bgcolor='white', height=500)
    fig.add_vline(x=0, line_width=1, line_dash='dash', line_color='gray')
    return fig


def make_failures_plot(df):
    fig = px.box(df, x='failures_label', y='G3', color='failures_label',
                 category_orders={'failures_label': failure_order},
                 color_discrete_sequence=['#2ecc71', '#f39c12', '#e74c3c', '#c0392b'],
                 labels={'failures_label': 'Past Failures', 'G3': 'Final Grade'},
                 title='Impact of Past Failures on Final Grade', points='outliers')
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', showlegend=False, height=500)
    return fig


def make_studytime_plot(df):
    fig = px.violin(df, x='studytime_label', y='G3', color='studytime_label',
                    category_orders={'studytime_label': study_order}, box=True, points='outliers',
                    labels={'studytime_label': 'Study Time', 'G3': 'Final Grade'},
                    title='Study Time Distribution vs Final Grade',
                    color_discrete_sequence=px.colors.sequential.Teal)
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', showlegend=False, height=500)
    return fig


def make_mother_education_plot(df):
    medu_avg = df.groupby('Medu_label')['G3'].mean().reset_index()
    medu_avg = medu_avg[medu_avg['Medu_label'].isin(medu_order)]
    medu_avg['order'] = medu_avg['Medu_label'].map({v: i for i, v in enumerate(medu_order)})
    medu_avg = medu_avg.sort_values('order')
    fig = px.bar(medu_avg, x='Medu_label', y='G3', color='G3',
                 color_continuous_scale='Blues',
                 labels={'Medu_label': "Mother's Education", 'G3': 'Average Grade'},
                 title="Mother's Education Impact on Student Performance", text_auto='.1f')
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', showlegend=False, height=500)
    fig.update_traces(textposition='outside')
    return fig


def make_goout_plot(df):
    fig = px.box(df, x='goout_label', y='G3', color='goout_label',
                 category_orders={'goout_label': goout_order},
                 labels={'goout_label': 'Going Out Frequency', 'G3': 'Final Grade'},
                 title='Social Activity vs Academic Performance', points='outliers')
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', showlegend=False, height=500)
    return fig


def make_school_plot(df):
    fig = px.histogram(df, x='G3', color='school', barmode='overlay', nbins=20,
                       opacity=0.7, labels={'G3': 'Final Grade', 'school': 'School'},
                       title='Grade Distribution by School Type',
                       color_discrete_map={'GP': '#3498db', 'MS': '#9b59b6'})
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=500)
    return fig


app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY], suppress_callback_exceptions=True)
app.title = 'Student Performance Dashboard'
server = app.server


def create_kpi_card(title, value, color):
    return dbc.Card(
        dbc.CardBody([
            html.H3(value, className='text-center fw-bold', style={'color': color}),
            html.P(title, className='text-center text-muted')
        ]),
        className='shadow-sm border-0',
        style={'borderRadius': '15px'}
    )


sidebar = dbc.Col([
    html.Div([
        html.H4("Student Analytics", className='text-center mb-4 fw-bold',
                style={'color': '#2c3e50', 'paddingTop': '20px'}),
        html.Hr(),
    ]),

    dbc.Card([
        dbc.CardHeader(html.H5("Filter Controls", className='mb-0 fw-bold')),
        dbc.CardBody([
            html.Label("Gender", className='fw-semibold mb-1'),
            dcc.Dropdown(
                id='dd-sex', clearable=False,
                options=[{'label': 'All Students', 'value': 'All'},
                         {'label': 'Female', 'value': 'F'},
                         {'label': 'Male', 'value': 'M'}],
                value='All', className='mb-3'
            ),

            html.Label("School", className='fw-semibold mb-1 mt-2'),
            dcc.Dropdown(
                id='dd-school', clearable=False,
                options=[{'label': 'All Schools', 'value': 'All'},
                         {'label': 'Gabriel Pereira (GP)', 'value': 'GP'},
                         {'label': 'Mousinho da Silveira (MS)', 'value': 'MS'}],
                value='All', className='mb-3'
            ),

            html.Label("Age Range", className='fw-semibold mb-1 mt-2'),
            dcc.RangeSlider(
                id='slider-age',
                min=int(stud_perf.age.min()), max=int(stud_perf.age.max()), step=1,
                value=[int(stud_perf.age.min()), int(stud_perf.age.max())],
                marks={i: str(i) for i in range(15, 23)},
                tooltip={'placement': 'bottom', 'always_visible': True},
                className='mb-3'
            ),

            html.Label("Minimum Absences", className='fw-semibold mb-1 mt-2'),
            dcc.Slider(
                id='slider-absences',
                min=0, max=int(stud_perf.absences.max()), step=1,
                value=0,
                marks={0: '0', 20: '20', 40: '40', 60: '60', 80: '80'},
                tooltip={'placement': 'bottom', 'always_visible': True},
                className='mb-3'
            ),

            html.Label("Study Time", className='fw-semibold mb-1 mt-2'),
            dcc.Dropdown(
                id='dd-studytime', clearable=False,
                options=[{'label': 'All', 'value': 'All'}] +
                        [{'label': label, 'value': str(key)} for key, label in studytime_labels.items()],
                value='All', className='mb-3'
            ),

            dbc.Button(
                "Apply Filters",
                id='btn-apply', color='primary', className='w-100 mt-3 fw-bold',
                style={'borderRadius': '10px', 'padding': '10px'}
            ),
        ])
    ], className='shadow-sm border-0', style={'borderRadius': '15px'}),

    html.Div(id='filter-summary', className='mt-3 text-center p-3 rounded',
             style={'backgroundColor': '#ecf0f1', 'borderRadius': '10px'}),
], width=3, style={'position': 'sticky', 'top': 20, 'height': '95vh', 'overflowY': 'auto', 'padding': '20px'})

tabs = dbc.Tabs([
    dbc.Tab(label="Overview", tab_id='tab-overview'),
    dbc.Tab(label="Grades and Study", tab_id='tab-grades'),
    dbc.Tab(label="Social and Family", tab_id='tab-social'),
], id='tabs', active_tab='tab-overview', className='mb-4')

app.layout = dbc.Container([
    dbc.Row([
        sidebar,
        dbc.Col([
            html.Div([
                html.H1("Student Performance Analytics", className='display-5 fw-bold mb-2',
                        style={'color': '#2c3e50'}),
                html.P("Mathematics Course Performance Analysis | Portugal Secondary School Dataset",
                       className='lead text-muted'),
                html.Hr(),
            ], className='mb-4'),
            tabs,
            html.Div(id='tab-content', className='mt-3'),
        ], width=9, style={'padding': '20px'})
    ])
], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh', 'padding': '0'})


def apply_filters(sex, school, age_range, min_abs, studytime):
    df = stud_perf.copy()
    if sex != 'All':
        df = df[df['sex'] == sex]
    if school != 'All':
        df = df[df['school'] == school]
    df = df[(df['age'] >= age_range[0]) & (df['age'] <= age_range[1])]
    df = df[df['absences'] >= min_abs]
    if studytime != 'All':
        df = df[df['studytime'] == int(studytime)]
    return df


@app.callback(
    Output('filter-summary', 'children'),
    Input('btn-apply', 'n_clicks'),
    State('dd-sex', 'value'),
    State('dd-school', 'value'),
    State('slider-age', 'value'),
    State('slider-absences', 'value'),
    State('dd-studytime', 'value'),
)
def update_summary(_, sex, school, age_range, min_abs, studytime):
    df = apply_filters(sex, school, age_range, min_abs, studytime)
    return html.Div([
        html.H6("Current Selection", className='fw-bold mb-2'),
        html.P(f"Students: {len(df):,}", className='mb-1'),
        html.P(f"Average Grade: {df['G3'].mean():.1f}/20", className='mb-0'),
    ])


@app.callback(
    Output('tab-content', 'children'),
    Input('tabs', 'active_tab'),
)
def render_tab(tab):
    if tab == 'tab-grades':
        return html.Div([
            dbc.Row([
                dbc.Col(dbc.Card([
                    dbc.CardHeader(html.H5("Grade Progression", className='fw-bold mb-0')),
                    dbc.CardBody(dcc.Graph(id='grades-fig1', config={'displayModeBar': False}))
                ], className='shadow-sm border-0', style={'borderRadius': '15px'}), width=7),
                dbc.Col(dbc.Card([
                    dbc.CardHeader(html.H5("Feature Correlations", className='fw-bold mb-0')),
                    dbc.CardBody(dcc.Graph(id='grades-fig2', config={'displayModeBar': False}))
                ], className='shadow-sm border-0', style={'borderRadius': '15px'}), width=5),
            ], className='mb-4'),
            dbc.Row([
                dbc.Col(dbc.Card([
                    dbc.CardHeader(html.H5("Impact of Past Failures", className='fw-bold mb-0')),
                    dbc.CardBody(dcc.Graph(id='grades-fig3', config={'displayModeBar': False}))
                ], className='shadow-sm border-0', style={'borderRadius': '15px'}), width=6),
                dbc.Col(dbc.Card([
                    dbc.CardHeader(html.H5("Study Time vs Performance", className='fw-bold mb-0')),
                    dbc.CardBody(dcc.Graph(id='grades-fig4', config={'displayModeBar': False}))
                ], className='shadow-sm border-0', style={'borderRadius': '15px'}), width=6),
            ]),
        ])
    elif tab == 'tab-social':
        return html.Div([
            dbc.Row([
                dbc.Col(dbc.Card([
                    dbc.CardHeader(html.H5("Mother's Education Impact", className='fw-bold mb-0')),
                    dbc.CardBody(dcc.Graph(id='social-fig1', config={'displayModeBar': False}))
                ], className='shadow-sm border-0', style={'borderRadius': '15px'}), width=6),
                dbc.Col(dbc.Card([
                    dbc.CardHeader(html.H5("Social Activity vs Performance", className='fw-bold mb-0')),
                    dbc.CardBody(dcc.Graph(id='social-fig2', config={'displayModeBar': False}))
                ], className='shadow-sm border-0', style={'borderRadius': '15px'}), width=6),
            ], className='mb-4'),
            dbc.Row([
                dbc.Col(dbc.Card([
                    dbc.CardHeader(html.H5("School Type Comparison", className='fw-bold mb-0')),
                    dbc.CardBody(dcc.Graph(id='social-fig3', config={'displayModeBar': False}))
                ], className='shadow-sm border-0', style={'borderRadius': '15px'}), width=12),
            ]),
        ])
    else:
        return html.Div([
            dbc.Row(id='kpi-row', className='mb-4 g-3'),
            dbc.Row([
                dbc.Col(dbc.Card([
                    dbc.CardHeader(html.H5("Grade Progression Analysis", className='fw-bold mb-0')),
                    dbc.CardBody(dcc.Graph(id='overview-fig1', config={'displayModeBar': False}))
                ], className='shadow-sm border-0', style={'borderRadius': '15px'}), width=12)
            ], className='mb-4'),
            dbc.Row([
                dbc.Col(dbc.Card([
                    dbc.CardHeader(html.H5("Impact of Past Failures", className='fw-bold mb-0')),
                    dbc.CardBody(dcc.Graph(id='overview-fig2', config={'displayModeBar': False}))
                ], className='shadow-sm border-0', style={'borderRadius': '15px'}), width=6),
                dbc.Col(dbc.Card([
                    dbc.CardHeader(html.H5("Study Time Effect", className='fw-bold mb-0')),
                    dbc.CardBody(dcc.Graph(id='overview-fig3', config={'displayModeBar': False}))
                ], className='shadow-sm border-0', style={'borderRadius': '15px'}), width=6),
            ]),
        ])


@app.callback(
    Output('kpi-row', 'children'),
    Output('overview-fig1', 'figure'),
    Output('overview-fig2', 'figure'),
    Output('overview-fig3', 'figure'),
    Input('btn-apply', 'n_clicks'),
    State('dd-sex', 'value'),
    State('dd-school', 'value'),
    State('slider-age', 'value'),
    State('slider-absences', 'value'),
    State('dd-studytime', 'value'),
)
def update_overview(_, sex, school, age_range, min_abs, studytime):
    df = apply_filters(sex, school, age_range, min_abs, studytime)

    avg_grade = df['G3'].mean()
    pass_rate = (df['G3'] >= 10).mean() * 100
    no_fail = (df['failures'] == 0).mean() * 100

    kpi_row = dbc.Row([
        dbc.Col(create_kpi_card("Average Final Grade", f"{avg_grade:.1f}/20", "#f39c12"), width=3),
        dbc.Col(create_kpi_card("Pass Rate", f"{pass_rate:.0f}%", "#2ecc71"), width=3),
        dbc.Col(create_kpi_card("Students Analyzed", f"{len(df):,}", "#3498db"), width=3),
        dbc.Col(create_kpi_card("No Prior Failures", f"{no_fail:.0f}%", "#9b59b6"), width=3),
    ], className='g-3')

    return kpi_row, make_scatter_plot(df), make_failures_plot(df), make_studytime_plot(df)


@app.callback(
    Output('grades-fig1', 'figure'),
    Output('grades-fig2', 'figure'),
    Output('grades-fig3', 'figure'),
    Output('grades-fig4', 'figure'),
    Input('btn-apply', 'n_clicks'),
    State('dd-sex', 'value'),
    State('dd-school', 'value'),
    State('slider-age', 'value'),
    State('slider-absences', 'value'),
    State('dd-studytime', 'value'),
)
def update_grades(_, sex, school, age_range, min_abs, studytime):
    df = apply_filters(sex, school, age_range, min_abs, studytime)
    return (make_scatter_plot(df), make_correlation_plot(df),
            make_failures_plot(df), make_studytime_plot(df))


@app.callback(
    Output('social-fig1', 'figure'),
    Output('social-fig2', 'figure'),
    Output('social-fig3', 'figure'),
    Input('btn-apply', 'n_clicks'),
    State('dd-sex', 'value'),
    State('dd-school', 'value'),
    State('slider-age', 'value'),
    State('slider-absences', 'value'),
    State('dd-studytime', 'value'),
)
def update_social(_, sex, school, age_range, min_abs, studytime):
    df = apply_filters(sex, school, age_range, min_abs, studytime)
    return (make_mother_education_plot(df), make_goout_plot(df), make_school_plot(df))


if __name__ == '__main__':
    app.run(debug=True, port=8050)