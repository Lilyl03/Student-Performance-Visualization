import os

import dash
import dash_bootstrap_components as dbc
import kagglehub
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import dcc, html, Input, Output, State
from plotly.subplots import make_subplots


def load_data():
    local = os.path.join(os.path.dirname(__file__), "student_data.csv")
    if os.path.exists(local):
        return pd.read_csv(local)
    path = kagglehub.dataset_download("devansodariya/student-performance-data")
    return pd.read_csv(os.path.join(path, "student_data.csv"))


stud_perf = load_data()

stud_perf['failures_label'] = stud_perf['failures'].map(
    {0: '0 failures', 1: '1 failure', 2: '2 failures', 3: '3+ failures'})
failure_order = ['0 failures', '1 failure', '2 failures', '3+ failures']

studytime_labels = {1: '< 2h', 2: '2–5h', 3: '5–10h', 4: '> 10h'}
stud_perf['studytime_label'] = stud_perf['studytime'].map(studytime_labels)
study_order = ['< 2h', '2–5h', '5–10h', '> 10h']

medu_labels = {0: 'None', 1: 'Primary (4th)', 2: 'Primary (9th)', 3: 'Secondary', 4: 'Higher Ed', 5: 'Unknown'}
stud_perf['Medu_label'] = stud_perf['Medu'].map(medu_labels)
medu_order = ['None', 'Primary (4th)', 'Primary (9th)', 'Secondary', 'Higher Ed']

goout_labels = {1: 'Very Low', 2: 'Low', 3: 'Medium', 4: 'High', 5: 'Very High'}
stud_perf['goout_label'] = stud_perf['goout'].map(goout_labels)
goout_order = ['Very Low', 'Low', 'Medium', 'High', 'Very High']

FAIL_COLORS = ['#2ca02c', '#f0ad4e', '#d62728', '#8b0000']
STUDY_COLORS = ['#c6dbef', '#6baed6', '#2171b5', '#08306b']
MEDU_COLORS = ['#feedde', '#fdbe85', '#fd8d3c', '#e6550d', '#a63603']
GOOUT_COLORS = ['#2ca02c', '#98df8a', '#ffbb78', '#ff7f0e', '#d62728']
SCHOOL_COLORS = {'GP': '#636EFA', 'MS': '#EF553B'}


#
def make_fig1a(df):
    fig = px.scatter(df, x='G1', y='G3', color='G2', color_continuous_scale='RdYlGn',
        labels={'G1': 'First Period Grade (G1)', 'G3': 'Final Grade (G3)', 'G2': 'Second Period Grade'},
        title='Past Grades vs Final Grade — G1 vs G3, colored by G2', hover_data=['G2', 'studytime', 'failures'],
        opacity=0.75, trendline='ols')
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', font_family='Arial', title_font_size=16)
    return fig


def make_fig1b(df):
    num_cols = df.select_dtypes(exclude='object').columns.tolist()
    corr_with_g3 = df[num_cols].corr()['G3'].drop('G3').sort_values()
    colors = ['#d62728' if v < 0 else '#2ca02c' for v in corr_with_g3.values]

    fig = go.Figure(go.Bar(x=corr_with_g3.values, y=corr_with_g3.index, orientation='h', marker_color=colors,
        hovertemplate='%{y}: %{x:.2f}<extra></extra>'))
    fig.update_layout(title='Correlation of All Numerical Variables with Final Grade (G3)',
        xaxis_title='Pearson Correlation Coefficient', yaxis_title='Variable', plot_bgcolor='white',
        paper_bgcolor='white', height=500, title_font_size=16)
    fig.add_vline(x=0, line_width=1, line_dash='dash', line_color='gray')
    return fig


def make_fig2a(df):
    fig = px.box(df, x='failures_label', y='G3', color='failures_label',
        category_orders={'failures_label': failure_order}, color_discrete_sequence=FAIL_COLORS,
        labels={'failures_label': 'Past Course Failures', 'G3': 'Final Grade (G3)'},
        title='Past Failures vs G3 - by Failure Count', points='outliers')
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', showlegend=False, title_font_size=16)
    return fig


def make_fig2b(df):
    fig = px.violin(df, x='studytime_label', y='G3', color='studytime_label',
        category_orders={'studytime_label': study_order}, box=True, points='outliers',
        labels={'studytime_label': 'Weekly Study Time', 'G3': 'Final Grade (G3)'},
        title='Study Time vs Grade - Distribution by Study Hours', color_discrete_sequence=px.colors.sequential.Teal)
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', showlegend=False, title_font_size=16)
    return fig


def make_fig3a(df):
    medu_avg = df.groupby('Medu_label')['G3'].mean().reset_index()
    medu_avg = medu_avg[medu_avg['Medu_label'].isin(medu_order)]
    medu_avg['order'] = medu_avg['Medu_label'].map({v: i for i, v in enumerate(medu_order)})
    medu_avg = medu_avg.sort_values('order')

    fig = px.bar(medu_avg, x='Medu_label', y='G3', color='G3', color_continuous_scale='Blues',
        labels={'Medu_label': "Mother's Education Level", 'G3': 'Average Final Grade (G3)'},
        title="Mother's Education vs Average Student Grade", text_auto='.1f',
        category_orders={'Medu_label': medu_order})
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', showlegend=False, coloraxis_showscale=False,
                      title_font_size=16)
    return fig


def make_fig3b(df):
    fig = px.box(df, x='goout_label', y='G3', color='goout_label', category_orders={'goout_label': goout_order},
        labels={'goout_label': 'Going Out Frequency', 'G3': 'Final Grade (G3)'},
        title='Going Out vs Grade - G3 by Social Activity', color_discrete_sequence=px.colors.sequential.Oranges[::-1],
        points='outliers')
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', showlegend=False, title_font_size=16)
    return fig


def make_fig3c(df):
    fig = px.histogram(df, x='G3', color='school', barmode='overlay', nbins=20, opacity=0.7,
        labels={'G3': 'Final Grade (G3)', 'school': 'School'}, title='Grade Distribution by School Type',
        color_discrete_map=SCHOOL_COLORS)
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', title_font_size=16, legend_title='School')
    return fig


def make_big_dashboard(df):
    num_cols = df.select_dtypes(exclude='object').columns.tolist()
    corr_g3 = df[num_cols].corr()['G3'].drop('G3').sort_values()

    medu_avg = (
        df[df['Medu_label'].isin(medu_order)].groupby('Medu_label')['G3'].mean().reindex(medu_order).reset_index())

    fig = make_subplots(rows=4, cols=2, specs=[[{}, {}], [{}, {}], [{}, {}], [{'colspan': 2}, None], ], subplot_titles=(
        'Past Grades → Final Grade (G1 vs G3)', 'Variable Correlations with G3', 'G3 by Past Course Failures',
        'G3 by Weekly Study Time', "G3 by Mother's Education Level", 'G3 by Going-Out Frequency',
        'Grade Distribution by School',), vertical_spacing=0.10, horizontal_spacing=0.10, )

    # row 1, col 1 — scatter G1 vs G3
    for i, (st, stlabel) in enumerate(zip([1, 2, 3, 4], study_order)):
        sub = df[df['studytime'] == st]
        fig.add_trace(go.Scatter(x=sub['G1'], y=sub['G3'], mode='markers',
            marker=dict(color=STUDY_COLORS[i], size=6, opacity=0.7), name=f'Study {stlabel}', legendgroup='studytime',
            legendgrouptitle_text='Study Time' if i == 0 else None, showlegend=True, ), row=1, col=1)

    m, b = np.polyfit(df['G1'], df['G3'], 1)
    x_line = np.array([df['G1'].min(), df['G1'].max()])
    fig.add_trace(go.Scatter(x=x_line, y=m * x_line + b, mode='lines', line=dict(color='black', dash='dash', width=1.5),
        name='Trend line', legendgroup='trendline', showlegend=True), row=1, col=1)

    # row 1, col 2 — correlation bar
    bar_colors = ['#d62728' if v < 0 else '#2ca02c' for v in corr_g3.values]
    fig.add_trace(go.Bar(x=corr_g3.values, y=corr_g3.index, orientation='h', marker_color=bar_colors,
        hovertemplate='%{y}: %{x:.2f}<extra></extra>', showlegend=False, name='Correlation'), row=1, col=2)
    fig.add_vline(x=0, line_width=1, line_dash='dash', line_color='gray', row=1, col=2)

    # row 2, col 1 — failures box
    for i, fl in enumerate(failure_order):
        sub = df[df['failures_label'] == fl]['G3']
        fig.add_trace(go.Box(y=sub, name=fl, marker_color=FAIL_COLORS[i], legendgroup='failures',
            legendgrouptitle_text='Past Failures' if i == 0 else None, showlegend=True, boxpoints='outliers'), row=2,
            col=1)

    # row 2, col 2 — study time box
    for i, st in enumerate(study_order):
        sub = df[df['studytime_label'] == st]['G3']
        fig.add_trace(go.Box(y=sub, name=st, marker_color=STUDY_COLORS[i], legendgroup='studytime2',
            legendgrouptitle_text='Study Time' if i == 0 else None, showlegend=True, boxpoints='outliers'), row=2,
            col=2)

    # row 3, col 1 — mother education bar
    fig.add_trace(go.Bar(x=medu_avg['Medu_label'], y=medu_avg['G3'], marker_color=MEDU_COLORS[:len(medu_avg)],
        text=medu_avg['G3'].round(1), textposition='outside', showlegend=False, name="Mother's Edu"), row=3, col=1)

    # row 3, col 2 — going out box
    for i, go_label in enumerate(goout_order):
        sub = df[df['goout_label'] == go_label]['G3']
        fig.add_trace(go.Box(y=sub, name=go_label, marker_color=GOOUT_COLORS[i], legendgroup='goout',
            legendgrouptitle_text='Going Out' if i == 0 else None, showlegend=True, boxpoints='outliers'), row=3, col=2)

    # row 4 — school histogram
    for school, color in SCHOOL_COLORS.items():
        sub = df[df['school'] == school]['G3']
        fig.add_trace(go.Histogram(x=sub, name=school, marker_color=color, opacity=0.7, nbinsx=20, legendgroup='school',
            legendgrouptitle_text='School' if school == 'GP' else None, ), row=4, col=1)

    fig.update_layout(title=dict(text='<b>Student Performance Dashboard</b>', font=dict(size=22), x=0.5),
        font=dict(family='Arial', size=12),
        legend=dict(font=dict(size=11), groupclick='toggleitem', tracegroupgap=15, bgcolor='rgba(255,255,255,0.9)',
                    bordercolor='lightgray', borderwidth=1), height=1600, width=1200, plot_bgcolor='white',
        paper_bgcolor='#f8f9fa', barmode='overlay')
    return fig


app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], suppress_callback_exceptions=True)
app.title = 'Student Performance Dashboard'
server = app.server  # for deployment


def card(title, children):
    return dbc.Card([dbc.CardHeader(html.H6(title, className='mb-0 fw-semibold')), dbc.CardBody(children)],
        className='shadow-sm mb-3')


sidebar = dbc.Col([html.H5('Student Dashboard', className='fw-bold mb-4 text-primary'),

    card('Filters', [html.Label('Gender', className='small fw-semibold'), dcc.Dropdown(id='dd-sex',
        options=[{'label': 'All', 'value': 'All'}, {'label': 'Female', 'value': 'F'}, {'label': 'Male', 'value': 'M'}],
        value='All', clearable=False, className='mb-3'),

        html.Label('School', className='small fw-semibold'), dcc.Dropdown(id='dd-school',
            options=[{'label': 'All schools', 'value': 'All'}, {'label': 'Gabriel Pereira (GP)', 'value': 'GP'},
                     {'label': 'Mousinho da Silveira (MS)', 'value': 'MS'}], value='All', clearable=False,
            className='mb-3'),

        html.Label('Age range', className='small fw-semibold'),
        dcc.RangeSlider(id='slider-age', min=int(stud_perf.age.min()), max=int(stud_perf.age.max()), step=1,
            value=[int(stud_perf.age.min()), int(stud_perf.age.max())],
            marks={i: str(i) for i in range(int(stud_perf.age.min()), int(stud_perf.age.max()) + 1)},
            tooltip={'placement': 'bottom', 'always_visible': False}, className='mb-3'),

        html.Label('Min absences (Page 2)', className='small fw-semibold'),
        dcc.Input(id='input-absences', type='number', value=0, min=0, max=int(stud_perf.absences.max()),
                  placeholder='Min absences…', debounce=True, className='form-control mb-3'),

        dbc.Button('Apply filters', id='btn-apply', color='primary', className='w-100'), ]),

    html.Hr(), html.Div(id='filter-summary', className='small text-muted'), ], width=2,
    style={'position': 'sticky', 'top': 0, 'height': '100vh', 'overflowY': 'auto', 'paddingTop': '20px'})

tabs = dbc.Tabs(
    [dbc.Tab(label='Overview', tab_id='tab-overview'), dbc.Tab(label='Grades & Studying', tab_id='tab-grades'),
        dbc.Tab(label='Social & Family', tab_id='tab-social'), ], id='tabs', active_tab='tab-overview',
    className='mb-4')

app.layout = dbc.Container([dbc.Row([sidebar, dbc.Col(
    [html.H2('Student Performance — Math Course', className='fw-bold mt-3 mb-1'),
        html.P('Portugal secondary school dataset  |  Use the filters on the left to explore.',
               className='text-muted mb-3'), tabs, html.Div(id='tab-content'), ], width=10), ])], fluid=True,
    style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})


def apply_filters(sex, school, age_range, min_abs):
    df = stud_perf.copy()
    if sex != 'All': df = df[df['sex'] == sex]
    if school != 'All': df = df[df['school'] == school]
    df = df[(df['age'] >= age_range[0]) & (df['age'] <= age_range[1])]
    if min_abs and min_abs > 0:
        df = df[df['absences'] >= min_abs]
    return df


@app.callback(Output('filter-summary', 'children'), Input('btn-apply', 'n_clicks'), State('dd-sex', 'value'),
    State('dd-school', 'value'), State('slider-age', 'value'), State('input-absences', 'value'), )
def update_summary(_, sex, school, age_range, min_abs):
    df = apply_filters(sex, school, age_range, min_abs)
    return f'{len(df)} students selected'


@app.callback(Output('tab-content', 'children'), Input('tabs', 'active_tab'), )
def render_tab(tab):
    if tab == 'tab-grades':  return grades_layout()
    if tab == 'tab-social':  return social_layout()
    return overview_layout()


def overview_layout():
    return html.Div([dbc.Row(id='kpi-cards', className='mb-3'), # The big combined subplots figure from cell 38
        card('Full Dashboard',
             [dcc.Graph(id='big-dashboard', figure=make_big_dashboard(stud_perf), style={'height': '1650px'})]), ])


@app.callback(Output('kpi-cards', 'children'), Output('big-dashboard', 'figure'), Input('btn-apply', 'n_clicks'),
    State('dd-sex', 'value'), State('dd-school', 'value'), State('slider-age', 'value'),
    State('input-absences', 'value'), )
def update_overview(_, sex, school, age_range, min_abs):
    df = apply_filters(sex, school, age_range, min_abs)

    avg_g3 = round(df['G3'].mean(), 2)
    pass_rate = round((df['G3'] >= 10).mean() * 100, 1)
    avg_abs = round(df['absences'].mean(), 1)
    no_fail = round((df['failures'] == 0).mean() * 100, 1)

    def kpi(label, value, color):
        return dbc.Col(dbc.Card(dbc.CardBody([html.P(label, className='small text-muted mb-1'),
            html.H4(str(value), className=f'fw-bold text-{color} mb-0'), ]), className='shadow-sm text-center'),
            width=3)

    cards = [kpi('Students selected', len(df), 'primary'), kpi('Avg final grade', f'{avg_g3}/20', 'success'),
        kpi('Pass rate (G3≥10)', f'{pass_rate}%', 'warning'), kpi('No prior failures', f'{no_fail}%', 'info'), ]

    return cards, make_big_dashboard(df)


# ─────────────────────────────────────────────
# PAGE 2 — GRADES & STUDYING
# ─────────────────────────────────────────────
def grades_layout():
    return html.Div([dbc.Row([dbc.Col(card('G1 vs G3 — scatter coloured by G2', dcc.Graph(id='fig1a')), width=7),
        dbc.Col(card('Correlation with G3', dcc.Graph(id='fig1b')), width=5), ]), dbc.Row(
        [dbc.Col(card('G3 by Past Failures', dcc.Graph(id='fig2a')), width=6),
            dbc.Col(card('G3 by Weekly Study Time', dcc.Graph(id='fig2b')), width=6), ]), ])


@app.callback(Output('fig1a', 'figure'), Output('fig1b', 'figure'), Output('fig2a', 'figure'),
    Output('fig2b', 'figure'), Input('btn-apply', 'n_clicks'), State('dd-sex', 'value'), State('dd-school', 'value'),
    State('slider-age', 'value'), State('input-absences', 'value'), )
def update_grades(_, sex, school, age_range, min_abs):
    df = apply_filters(sex, school, age_range, min_abs)
    return make_fig1a(df), make_fig1b(df), make_fig2a(df), make_fig2b(df)


# ─────────────────────────────────────────────
# PAGE 3 — SOCIAL & FAMILY
# ─────────────────────────────────────────────
def social_layout():
    return html.Div([dbc.Row([dbc.Col(card("Mother's Education vs Avg G3", dcc.Graph(id='fig3a')), width=6),
        dbc.Col(card('Going Out Frequency vs G3', dcc.Graph(id='fig3b')), width=6), ]),
        dbc.Row([dbc.Col(card('Grade Distribution by School', dcc.Graph(id='fig3c')), width=12), ]), ])


@app.callback(Output('fig3a', 'figure'), Output('fig3b', 'figure'), Output('fig3c', 'figure'),
    Input('btn-apply', 'n_clicks'), State('dd-sex', 'value'), State('dd-school', 'value'), State('slider-age', 'value'),
    State('input-absences', 'value'), )
def update_social(_, sex, school, age_range, min_abs):
    df = apply_filters(sex, school, age_range, min_abs)
    return make_fig3a(df), make_fig3b(df), make_fig3c(df)


# ─────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=8050)
