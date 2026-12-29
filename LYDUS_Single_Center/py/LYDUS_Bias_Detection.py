import yaml
import argparse
import pandas as pd
import numpy as np
import openai
import gc
import sys
import os
import contextlib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import re
from LYDUS_Completeness import get_completeness
from LYDUS_Date_Validity import get_date_validity
from LYDUS_Classification import get_classification
from LYDUS_Preciseness import get_preciseness
from LYDUS_Range_Validity import get_range_validity
from LYDUS_Format_Validity import get_code_validity
from LYDUS_Sequence_Validity import get_sequence_validity
from LYDUS_Cross_Sectional_Consistency import get_cross_sectional_consistency
from LYDUS_Time_Series_Consistency import get_time_series_consistency
from LYDUS_Fidelity import get_structured_fidelity
from LYDUS_Note_Fidelity import get_unstructured_fidelity
from LYDUS_Note_Accuracy import get_unstructured_accuracy
from LYDUS_Class_Diversity import get_class_diversity
from LYDUS_Instance_Diversity import get_instance_diversity
from LYDUS_Vocabulary_Diversity import get_vocabulary_diversity
from LYDUS_Sentence_Diversity import get_sentence_diversity
from LYDUS_Logical_Accuracy import get_logical_accuracy

# gpt-4o / gpt-4.1 style models are called with temperature=0 (reproducible); reasoning models (gpt-5*, o1/o3/o4*)
# reject temperature/top_p/penalties, so nothing is sent and their default reasoning effort is used
def chat_params(model, temperature=0, **classic_only):
    if re.match(r'(gpt-5|o\d)', str(model or '').strip(), re.IGNORECASE):
        return {}
    return {'temperature': temperature, **classic_only}

# remove ```lang ... ``` fences that models often wrap around structured answers
def strip_code_fence(text):
    text = re.sub(r'```[^\n]*\n', '', (text or '').strip())
    return text.replace('```', '').strip()

AGE_BINS = [0, 10, 20, 30, 40, 50, 60, 70, 80, np.inf]   # MIMIC shifts ages > 89 to ~300 years -> '80+'
AGE_LABELS = ['0-9', '10-19', '20-29', '30-39', '40-49', '50-59', '60-69', '70-79', '80+']


@contextlib.contextmanager
def suppress_output():
    with open(os.devnull, 'w') as f:
        with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            yield


def make_var_list_text(var_list): # 그룹핑 위한 - 변수 리스트 txt화
    return ', '.join(var_list)


def llm_ask_column(client, model_ver, var_list, target_concept, patient_coverage): # 그룹핑 위한 - 그룹 기준 변수 질의
    """Ask the LLM which 'TABLE - variable' entries hold target_concept (one per line), keep those that
    are in var_list, and return the one recorded for the most patients (None if there is none).
    A dataset can hold the same concept in several places (e.g. MIMIC ADMISSIONS ETHNICITY and a
    CHARTEVENTS 'Race' item recorded for few patients), so the choice is not left to the LLM alone."""
    system_prompt = f'''You are a medical data expert.
    A list of variable names (formatted as 'TABLE - variable') will be provided.
    From the provided variables, select every variable (at most 3) that directly records **{target_concept}**.
    Respond with **only** the variable names, one per line, no additional explanation.
    Return each name **exactly as it appears** in the provided list.
    If no appropriate variable is found, respond with 'None'.'''

    user_prompt = f'''List of variable names : {make_var_list_text(var_list)}'''

    response = client.chat.completions.create(
        model = model_ver,
        messages = [{'role' : 'system', 'content' : system_prompt},
                    {'role' : 'user', 'content' : user_prompt}],
        **chat_params(model_ver)
    )

    lower = {v.lower() : v for v in var_list}
    candidates = []
    for line in strip_code_fence(response.choices[0].message.content or '').splitlines() :
        name = lower.get(line.strip().strip('-*\'"`,').strip().lower())   # 'None' or names not in the list are dropped
        if name and name not in candidates :
            candidates.append(name)
    if not candidates :
        return None
    return max(candidates, key = lambda c : patient_coverage.get(c, 0))


def _logical_accuracy(quiq, config, targets):
    """Logical accuracy over a fixed list of targets (manual mode, one target at a time), so that
    every group is evaluated on the same targets. Targets missing in a group are skipped."""
    total_num = 0
    outlier_num = 0
    for target in targets :
        try :
            var_list_target, dict_total, dict_outlier = get_logical_accuracy(
                quiq, config['model_ver'], config['api_key'], True, target,
                config['automatic_num'], config['recommend_num'])
        except Exception :
            continue
        for name in var_list_target :
            if name in dict_total and name in dict_outlier :
                total_num += len(dict_total[name])
                outlier_num += len(dict_outlier[name])
    return round((total_num - outlier_num) / total_num * 100, 2) if total_num > 0 else np.nan


def run_all_metrics(g, quiq, via, config): ####### 그룹별로 돌아감.
    """
    Runs all available metrics on the provided dataframe.
    Returns a dictionary of {(metric_name, group): score}.
    """
    scores = {}

    def run(name, func):
        print(f'<{name}>')
        gc.collect()
        try :
            with suppress_output() :
                result = func()
            if isinstance(result, dict) :
                for k, v in result.items() :
                    scores[(k, g)] = v
            else :
                scores[(name, g)] = result
        except Exception as e :
            print(f'Error calculating {name}: {e}')
            scores[(name, g)] = np.nan

    def ratio(valid, total) :
        return round(valid / total * 100, 2) if total > 0 else np.nan

    def range_validity() :
        _, df, _ = get_range_validity(quiq)
        return ratio(df['Total_num'].sum() - df['Outlier_total_num'].sum(), df['Total_num'].sum())

    def date_validity() :
        _, df = get_date_validity(quiq, config['model_ver'], config['api_key'])
        return ratio(df['Total_date'].sum() - df['Invalid_date'].sum(), df['Total_date'].sum())

    def format_validity() :
        _, df, _ = get_code_validity(quiq, via, config['model_ver'], config['api_key'])
        return ratio(df['Total_code'].sum() - df['Invalid_code'].sum(), df['Total_code'].sum())

    def sequence_validity() :
        _, df = get_sequence_validity(quiq, config['model_ver'], config['api_key'])
        return ratio(df['Total_num'].sum() - df['Invalid_num'].sum(), df['Total_num'].sum())

    def completeness() :
        df = get_completeness(quiq)
        return ratio(df['Total_num'].sum() - df['Null_num'].sum(), df['Total_num'].sum())

    def cross_sectional() :
        average_consistency, _, _ = get_cross_sectional_consistency(quiq, via, config['model_ver'], config['api_key'])
        return round(average_consistency * 100, 2)

    def time_series() :
        _, df = get_time_series_consistency(config['save_path'], quiq)
        return ratio(df['Total_time_point'].sum() - df['Change_point'].sum(), df['Total_time_point'].sum())

    def class_diversity() :
        df, _ = get_class_diversity(quiq)
        df = df.dropna(subset = ['Class_diversity (%)'])   # single-class variables are excluded, as in the metric script
        total = df['Total Number of Data'].sum()
        return round((df['Total Number of Data'] * df['Class_diversity (%)']).sum() / total, 2) if total > 0 else np.nan

    def instance_diversity() :
        _, weighted_instance_diversity = get_instance_diversity(quiq)
        return weighted_instance_diversity

    def fidelity() :
        df = get_structured_fidelity(quiq)
        total = df['Patient_num'].sum()
        return round((df['Patient_num'] * df['Mean']).sum() / total, 2) if total > 0 else np.nan

    def preciseness() :
        df, _ = get_preciseness(quiq)
        total = df['Total_num'].sum()
        return round((df['Total_num'] * df['Preciseness (%)']).sum() / total, 2) if total > 0 else np.nan

    def classification() :
        _, _, (acc, prec, rec, f1, auroc) = get_classification(quiq)
        return {'Accuracy' : acc, 'Precision' : prec, 'Recall' : rec, 'F1score' : f1, 'AUROC' : auroc}

    def note_fidelity() :
        result_df = get_unstructured_fidelity(quiq, config['model_ver'], config['api_key'])[2]
        return round(result_df['Fidelity_results'].mean(), 2)

    def note_accuracy() :
        _, _, result_df, _ = get_unstructured_accuracy(quiq, config['model_ver'], config['api_key'])
        return round(result_df['Accuracy_results'].mean(), 2)

    def vocabulary_diversity() :
        return get_vocabulary_diversity(quiq, top_n = 10)[0]

    def sentence_diversity() :
        return get_sentence_diversity(quiq, top_n = 10)[0]

    run('Range Validity', range_validity)
    run('Date Validity', date_validity)
    run('Format Validity', format_validity)
    run('Sequence Validity', sequence_validity)
    run('Completeness', completeness)
    run('Logical Accuracy', lambda : _logical_accuracy(quiq, config, config['logical_targets']))
    run('Cross Sectional Consistency', cross_sectional)
    run('Time Series Consistency', time_series)
    run('Class Diversity', class_diversity)
    run('Instance Diversity', instance_diversity)
    run('Fidelity', fidelity)
    run('Preciseness', preciseness)
    run('Classification', classification)
    run('Note Fidelity', note_fidelity)
    run('Note Accuracy', note_accuracy)
    run('Vocabulary Diversity', vocabulary_diversity)
    run('Sentence Diversity', sentence_diversity)

    return scores


def _group_results(df_merged, column, via, config, order = None):
    """Run every metric for each group of `column` (rows whose group is missing are left out)
    and add Mean and GDI (largest absolute deviation of a group from the mean)."""
    df_valid = df_merged.dropna(subset = [column])
    groups = order if order is not None else sorted(df_valid[column].unique(), key = str)
    results = pd.DataFrame()
    for g in groups :
        temp_group = df_valid[df_valid[column] == g]
        if len(temp_group) == 0 :
            continue
        print(f'\n########## {column} - {g} ({temp_group["Patient_id"].nunique()} patients) ##########')
        gc.collect()
        scores = run_all_metrics(g, temp_group, via, config)
        metric_order = list(dict.fromkeys(m for m, _ in scores))   # keep the order the metrics were run in
        temp_results = pd.Series(scores).unstack().reindex(metric_order)
        results = pd.concat([results, temp_results], axis = 1)
    if len(results) > 0 :
        group_cols = list(results.columns)
        results['Mean'] = results[group_cols].mean(axis = 1)
        results['GDI'] = results[group_cols].sub(results['Mean'], axis = 0).abs().max(axis = 1)
        results.index.name = 'Metric'
    return results


def get_bias_detection(quiq, via, config):

    # 사전 설정
    client = openai.OpenAI(api_key = config['api_key'])
    model_ver = config['model_ver']

    quiq = quiq.copy()
    quiq['identifier'] = quiq['Original_table_name'].astype(str) + ' - ' + quiq['Variable_name'].astype(str)

    # Group별 컬럼명 인식 (table-qualified, so the same variable name in another table is not mixed in)
    print("Identify the variables needed for grouping")
    var_list = list(quiq['identifier'].unique())
    patient_coverage = quiq.dropna(subset = ['Value']).groupby('identifier')['Patient_id'].nunique().to_dict()

    sex_col = llm_ask_column(client, model_ver, var_list, "biological sex", patient_coverage)
    print(f"Sex column: {sex_col}")
    race_col = llm_ask_column(client, model_ver, var_list, "race or ethnicity", patient_coverage)
    print(f"Race column: {race_col}")
    birth_col = llm_ask_column(client, model_ver, var_list, "date of birth", patient_coverage)
    print(f"Birth Date column: {birth_col}")

    # 개인의 Group 정보 수집 (one value per patient)
    print("Collect patient's demographics")
    demo = pd.DataFrame({'Patient_id' : quiq['Patient_id'].dropna().unique()})
    for col, new_name in ((sex_col, 'Sex'), (race_col, 'Race'), (birth_col, 'BirthDate')) :
        if col is None :
            continue
        values = quiq.loc[quiq['identifier'] == col, ['Patient_id', 'Value']].dropna()
        values = values.groupby('Patient_id')['Value'].first().rename(new_name)
        demo = demo.merge(values, left_on = 'Patient_id', right_index = True, how = 'left')

    # Age: one age per patient = age at the patient's first recorded event,
    # so every record of a patient falls in the same age group (rows without Event_date included)
    if 'BirthDate' in demo.columns :
        print("Calculate age")
        birth = pd.to_datetime(demo['BirthDate'], errors = 'coerce')
        first_event = pd.to_datetime(quiq['Event_date'], errors = 'coerce').groupby(quiq['Patient_id']).min()
        ref = demo['Patient_id'].map(first_event)
        age = (ref.dt.year - birth.dt.year
               - ((ref.dt.month < birth.dt.month) | ((ref.dt.month == birth.dt.month) & (ref.dt.day < birth.dt.day))))
        age = age.where(age >= 0)
        demo['Age_Group'] = pd.cut(age, bins = AGE_BINS, labels = AGE_LABELS, right = False)

    # Demographic 정보 원래 QUIQ에 붙여주기 (환자 id 기준)
    df_merged = quiq.drop(columns = ['identifier']).merge(demo, on = 'Patient_id', how = 'left')
    del quiq, demo
    gc.collect()

    # Logical accuracy: in automatic mode the targets are chosen once on the whole data and then
    # used for every group; otherwise each group would be scored on different LLM-chosen targets.
    if config['operation_type_manual'] :
        config['logical_targets'] = [config['target_variable']]
    else :
        print("Choose logical accuracy targets on the whole data")
        try :
            with suppress_output() :
                targets, _, _ = get_logical_accuracy(df_merged, model_ver, config['api_key'], False, None,
                                                     config['automatic_num'], config['recommend_num'])
            config['logical_targets'] = [t for t in targets if t]
        except Exception as e :
            print(f'Error choosing logical accuracy targets: {e}')
            config['logical_targets'] = []
        print(f"Logical accuracy targets: {config['logical_targets']}")

    # group별 metric 값 계산 (missing group values are dropped per grouping, not across groupings)
    df_sex_results = _group_results(df_merged, 'Sex', via, config) if 'Sex' in df_merged.columns else pd.DataFrame()
    df_race_results = _group_results(df_merged, 'Race', via, config) if 'Race' in df_merged.columns else pd.DataFrame()
    df_age_results = _group_results(df_merged, 'Age_Group', via, config, order = AGE_LABELS) if 'Age_Group' in df_merged.columns else pd.DataFrame()

    return df_sex_results, df_race_results, df_age_results


if __name__ == '__main__':
    print('<LYDUS - Bias Detection>')

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str)
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    quiq_path = config.get('quiq_path')
    via_path = config.get('via_path')
    save_path = config.get('save_path')

    quiq = pd.read_csv(quiq_path, keep_default_na = False, na_values = [''])
    via = pd.read_csv(via_path)

    config = {'model_ver' : config.get('model_ver'),
              'api_key' : config.get('api_key'),
              'operation_type_manual' : bool(config.get('operation_type_manual')),
              'target_variable' : config.get('target_variable'),
              'automatic_num' : config.get('automatic_num'),
              'recommend_num' : config.get('recommend_num'),
              'save_path' : -1}   # -1: metric scripts do not save their own plots

    df_sex_results, df_race_results, df_age_results = get_bias_detection(quiq, via, config)

    os.makedirs(save_path, exist_ok = True)
    # index = metric name
    if len(df_sex_results) > 0 :
        df_sex_results.to_csv(save_path + '/bias_sex_summary.csv')
    if len(df_race_results) > 0 :
        df_race_results.to_csv(save_path + '/bias_race_summary.csv')
    if len(df_age_results) > 0 :
        df_age_results.to_csv(save_path + '/bias_age_summary.csv')

    print('\n<SUCCESS>')
