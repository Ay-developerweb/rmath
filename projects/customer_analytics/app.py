from flask import Flask, render_template, request, redirect, url_for, flash
import math
import os
import pandas as pd
from datetime import datetime
from rmath import Vector, Array
from rmath import stats as rm_stats

app = Flask(__name__)
app.secret_key = os.urandom(24)
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200 MB

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


def stats_summary(df: pd.DataFrame):
    numeric = df.select_dtypes(include=['number'])
    summary = []

    for col in numeric.columns:
        values = clean_numeric_values(numeric[col].tolist())
        if not values:
            continue
        vec = Vector(values)
        standardized = vec.standardize()
        outlier_mask = standardized.abs().gt_mask(3.0)
        outlier_count = sum(1 for outlier in outlier_mask if outlier)
        unique_count = len(vec.unique().tolist())
        summary.append({
            'column': col,
            'count': len(values),
            'mean': float(vec.mean()),
            'variance': float(rm_stats.variance(vec)),
            'std_dev': float(rm_stats.std_dev(vec)),
            'min': float(vec.min()),
            'max': float(vec.max()),
            'range': float(vec.max() - vec.min()),
            'q1': float(vec.percentile(25.0)),
            'q3': float(vec.percentile(75.0)),
            'median': float(rm_stats.median(vec)),
            'mode': float(rm_stats.mode(vec)),
            'skewness': float(rm_stats.skewness(vec)),
            'kurtosis': float(rm_stats.kurtosis(vec)),
            'iqr': float(rm_stats.iqr(vec)),
            'mad': float(rm_stats.mad(vec)),
            'unique_count': unique_count,
            'outlier_count': outlier_count,
        })

    return summary


def list_uploaded_files():
    files = []
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        return files

    for filename in sorted(os.listdir(app.config['UPLOAD_FOLDER'])):
        if not filename.lower().endswith(('.csv', '.xls', '.xlsx')):
            continue
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        stat = os.stat(path)
        files.append({
            'name': filename,
            'size': stat.st_size,
            'modified': datetime.fromtimestamp(stat.st_mtime),
        })

    return files


def clean_numeric_values(values):
    cleaned = []
    for v in values:
        try:
            value = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(value):
            continue
        cleaned.append(value)
    return cleaned


def load_dataset(path: str, filename: str) -> pd.DataFrame:
    if filename.lower().endswith('.csv'):
        try:
            arr, headers = Array.load_csv_with_header(path)
            return pd.DataFrame(arr, columns=headers)
        except Exception:
            return pd.read_csv(path)
    return pd.read_excel(path)


def dataset_overview(df: pd.DataFrame):
    numeric = df.select_dtypes(include=['number'])
    numeric_array = Array.from_dataframe(numeric) if not numeric.empty else None
    missing_total = int(df.isna().sum().sum())
    missing_by_col = df.isna().sum().loc[lambda x: x > 0].sort_values(ascending=False).head(5).to_dict()
    duplicate_count = int(df.duplicated().sum())
    total_cells = len(df) * len(df.columns) if len(df.columns) else 0
    completeness_percent = round((1 - missing_total / total_cells) * 100, 2) if total_cells else 100.0

    return {
        'row_count': len(df),
        'col_count': len(df.columns),
        'numeric_count': numeric_array.ncols() if numeric_array is not None else 0,
        'numeric_ratio': round((numeric_array.ncols() / len(df.columns)) * 100, 1) if numeric_array is not None and len(df.columns) else 0.0,
        'missing_total': missing_total,
        'missing_ratio': round(missing_total / total_cells * 100, 1) if total_cells else 0.0,
        'missing_by_col': missing_by_col,
        'duplicate_count': duplicate_count,
        'duplicate_ratio': round(duplicate_count / len(df) * 100, 2) if len(df) else 0.0,
        'completeness_percent': completeness_percent,
        'summary': stats_summary(numeric),
    }


@app.route('/')
def home():
    uploaded_files = list_uploaded_files()
    latest = uploaded_files[-1] if uploaded_files else None
    latest_stats = None
    if latest:
        latest_stats = dataset_overview(load_dataset(os.path.join(app.config['UPLOAD_FOLDER'], latest['name']), latest['name']))
    return render_template('home.html', uploaded_files=uploaded_files, latest_stats=latest_stats)


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file:
            flash('Please choose a file to upload.', 'error')
            return redirect(request.url)

        filename = file.filename
        if not filename.lower().endswith(('.csv', '.xls', '.xlsx')):
            flash('Upload a CSV or Excel file only.', 'error')
            return redirect(request.url)

        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(path)
        flash(f'Uploaded {filename} successfully.', 'success')
        return redirect(url_for('preview', filename=filename))

    uploaded_files = list_uploaded_files()
    return render_template('upload.html', uploaded_files=uploaded_files)


@app.route('/preview/<filename>')
def preview(filename):
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(path):
        flash('File not found.', 'error')
        return redirect(url_for('upload'))

    df = load_dataset(path, filename)

    preview_rows = df.head(6).to_dict(orient='records')
    columns = df.columns.tolist()
    summary = stats_summary(df)
    overview = dataset_overview(df)

    return render_template('preview.html', filename=filename, columns=columns, rows=preview_rows, summary=summary, overview=overview)


@app.route('/analysis/<filename>')
def analysis(filename):
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(path):
        flash('File not found.', 'error')
        return redirect(url_for('upload'))

    df = load_dataset(path, filename)
    numeric = df.select_dtypes(include=['number']).astype(float)
    if numeric.empty:
        flash('No numeric columns found for analytics.', 'error')
        return redirect(url_for('preview', filename=filename))

    columns = numeric.columns.tolist()
    numeric_array = Array.from_dataframe(numeric)

    corr_matrix = numeric_array.correlation_matrix().tolist()
    cov_matrix = numeric_array.covariance().tolist()

    top_correlations = []
    top_covariances = []
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            top_correlations.append({
                'x': columns[i],
                'y': columns[j],
                'correlation': corr_matrix[i][j]
            })
            top_covariances.append({
                'x': columns[i],
                'y': columns[j],
                'covariance': cov_matrix[i][j]
            })

    top_correlations = sorted(top_correlations, key=lambda x: abs(x['correlation']), reverse=True)[:8]
    top_covariances = sorted(top_covariances, key=lambda x: abs(x['covariance']), reverse=True)[:8]

    regression_models = []
    for item in top_correlations[:3]:
        x_vals = numeric[item['x']].tolist()
        y_vals = numeric[item['y']].tolist()
        paired = [
            (float(x), float(y))
            for x, y in zip(x_vals, y_vals)
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not (math.isnan(x) or math.isnan(y))
        ]
        if len(paired) >= 2:
            x_vec = Vector([x for x, _ in paired])
            y_vec = Vector([y for _, y in paired])
            lr = rm_stats.linear_regression(x_vec, y_vec)
            regression_models.append({
                'x': item['x'],
                'y': item['y'],
                'slope': float(lr.get('slope', 0.0)),
                'intercept': float(lr.get('intercept', 0.0)),
                'r_squared': float(lr.get('r_squared', 0.0)),
            })

    overview = dataset_overview(df)

    return render_template(
        'analysis.html',
        filename=filename,
        columns=columns,
        corr_matrix=corr_matrix,
        cov_matrix=cov_matrix,
        top_correlations=top_correlations,
        top_covariances=top_covariances,
        regression_models=regression_models,
        overview=overview,
    )


@app.route('/settings')
def settings():
    return render_template('settings.html')


if __name__ == '__main__':
    app.run(debug=True)
