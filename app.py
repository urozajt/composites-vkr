import json
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import joblib
import pandas as pd
from flask import Flask, render_template, request
from tensorflow import keras

FOLDER = Path(__file__).parent / 'models'
MODULUS = 'Модуль упругости при растяжении, ГПа'
STRENGTH = 'Прочность при растяжении, МПа'
RATIO = 'Соотношение матрица-наполнитель'
ANGLE = 'Угол нашивки, град'

app = Flask(__name__)

# Модели загружаются один раз при запуске
info = json.loads((FOLDER / 'info.json').read_text(encoding='utf-8'))
modulus_model = joblib.load(FOLDER / 'modulus.joblib')
strength_model = joblib.load(FOLDER / 'strength.joblib')
ratio_model = keras.models.load_model(FOLDER / 'ratio.keras')
ratio_scaler = joblib.load(FOLDER / 'ratio_scaler.joblib')


def text(number, digits=2):
    return f'{number:.{digits}f}'.replace('.', ',')


def make_fields(names, form):
    """Собирает поля формы"""
    fields = []
    for i, name in enumerate(names):
        default = 0 if name == ANGLE else info['median'][name]
        value = form.get(f'f{i}', f'{default:g}'.replace('.', ','))
        fields.append({
            'id': f'f{i}', 'name': name, 'value': value, 'is_angle': name == ANGLE,
            'low': text(info['min'][name]), 'high': text(info['max'][name]),
        })
    return fields


def read_values(names, fields):
    """Проверяет ввод"""
    values, errors, warnings = {}, [], []
    for name, field in zip(names, fields):
        raw = field['value'].strip().replace(',', '.').replace(' ', '')
        try:
            number = float(raw)
            if not abs(number) < 1e9:
                raise ValueError
        except ValueError:
            errors.append(f'«{name}»: нужно ввести число')
            continue
        if name == ANGLE and number not in (0, 90):
            errors.append(f'«{name}»: возможны только значения 0 и 90')
        elif not info['min'][name] <= number <= info['max'][name]:
            warnings.append(f'«{name}»: значение вне диапазона обучающих данных, '
                            'прогноз менее надёжен')
        values[name] = number
    if errors:
        return None, errors, warnings
    return pd.DataFrame([values], columns=names), errors, warnings


def answer(name, value, unit):
    return {'name': name, 'value': text(value), 'unit': unit,
            'mae': text(info['mae'][name]), 'mean': text(info['mean'][name])}


@app.route('/', methods=['GET', 'POST'])
def properties():
    names = info['features']
    fields = make_fields(names, request.form)
    answers, errors, warnings = [], [], []
    if request.method == 'POST':
        table, errors, warnings = read_values(names, fields)
        if table is not None:
            answers = [
                answer(MODULUS, float(modulus_model.predict(table)[0]), 'ГПа'),
                answer(STRENGTH, float(strength_model.predict(table)[0]), 'МПа'),
            ]
    return render_template('index.html', page='properties', fields=fields,
                           answers=answers, errors=errors, warnings=warnings)


@app.route('/ratio', methods=['GET', 'POST'])
def ratio():
    names = info['nn_features']
    fields = make_fields(names, request.form)
    answers, errors, warnings = [], [], []
    if request.method == 'POST':
        table, errors, warnings = read_values(names, fields)
        if table is not None:
            value = ratio_model.predict(ratio_scaler.transform(table), verbose=0)
            answers = [answer(RATIO, float(value[0][0]), '')]
    return render_template('index.html', page='ratio', fields=fields,
                           answers=answers, errors=errors, warnings=warnings)


if __name__ == '__main__':
    print('http://127.0.0.1:5000')
    app.run(host='127.0.0.1', port=5000)
