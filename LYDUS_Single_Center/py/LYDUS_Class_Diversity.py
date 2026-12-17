import os
import yaml
import argparse
import pandas as pd
from collections import Counter

def _filter_categorical(df:pd.DataFrame) -> pd.DataFrame:
    
    df = df[~df['Mapping_info_1'].str.contains('note|code|date', case=False, na=False)]
    
    df = df[df['Is_categorical'] == 1]
    
    df = df.dropna(subset = 'Value')
    
    df['Value'] = df['Value'].astype(str)
    
    return df


def _calculate_diversity(class_values:pd.Series):
     
    filtered_values = class_values.dropna()
    class_counter = Counter(filtered_values).most_common()
    class_num = len(class_counter)
    total_num = len(filtered_values)
    
    probabilities = [count / total_num for _, count in class_counter]
    simpson_diversity = sum(prob**2 for prob in probabilities)

    # normalized Gini-Simpson: (1 - sum p^2) / (1 - 1/K), K = number of classes
    # -> evenness on a 0-1 scale regardless of how many classes a variable has;
    #    a single class has no evenness to measure -> NaN, excluded from the weighted average
    simpson_diversity_score = float('nan') if class_num <= 1 else (1 - simpson_diversity) / (1 - 1 / class_num)
    
    return simpson_diversity_score, class_counter, class_num, total_num



def _calculate_and_plot_diversity(df:pd.DataFrame) :

    diversity_results = []
    dict_variable_counts = {}
    
    df_grouped_idx = df.groupby(['Original_table_name', 'Variable_name']).count().sort_values(by = 'Value', ascending = False).index
    df['identifier'] = df['Original_table_name'] + ' - ' + df['Variable_name']

    for idx in df_grouped_idx :
        table_name = idx[0]
        variable_name = idx[1]

        current_identifier = f'{table_name} - {variable_name}'
        print(current_identifier)
        
        filtered_df = df[df['identifier'] == current_identifier]

        class_values = filtered_df['Value'] 
        simpson_diversity_score, class_counter, class_num, total_num = _calculate_diversity(class_values)
        
        diversity_results.append({
            'Original_table_name': filtered_df['Original_table_name'].unique()[0],
            'Variable_name': filtered_df['Variable_name'].unique()[0],
            'Total Number of Data': total_num,
            'Number of Classes': class_num,
            'Class_diversity (%)': round(simpson_diversity_score * 100, 2)
        })
        
        class_counts = pd.DataFrame(class_counter, columns=['Class', 'Count'])
        dict_variable_counts[current_identifier] = class_counts

    return diversity_results, dict_variable_counts

def get_class_diversity(quiq:pd.DataFrame) -> pd.DataFrame:
    
    quiq['Mapping_info_1'] = quiq['Mapping_info_1'].astype(str)
    quiq['Mapping_info_2'] = quiq['Mapping_info_2'].astype(str)
    quiq['Is_categorical'] = pd.to_numeric(quiq['Is_categorical'], errors = 'coerce')

    df_categorical = _filter_categorical(quiq)
    assert len(df_categorical) > 0, 'FAIL : No data matching the criteria found.'

    diversity_results, dict_variable_counts = _calculate_and_plot_diversity(df_categorical)
    results_df = pd.DataFrame(diversity_results)

    return results_df, dict_variable_counts


if __name__ == '__main__' :
    print('<LYDUS - Class Diversity>\n')
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type = str)
    args = parser.parse_args()
    
    with open(args.config, 'r', encoding = 'utf-8') as file :
        config = yaml.safe_load(file)
        
    quiq_path = config.get('quiq_path')
    quiq = pd.read_csv(quiq_path, keep_default_na = False, na_values = [''])
    save_path = config.get('save_path')
    os.makedirs(save_path, exist_ok = True)
    
    df_summary, dict_variable_counts = get_class_diversity(quiq)

    df_evaluated = df_summary.dropna(subset = ['Class_diversity (%)'])  # single-class variables excluded
    total_num = df_evaluated['Total Number of Data'].sum()
    class_diversity_mul_num = (df_evaluated['Total Number of Data'] * df_evaluated['Class_diversity (%)']).sum()

    weighted_class_diversity = class_diversity_mul_num / total_num
    weighted_class_diversity = round(weighted_class_diversity, 2)

    with open(save_path + '/class_diversity_total.txt', 'w', encoding = 'utf-8') as file :
        file.write(f'Weighted Class Diversity (%) = {weighted_class_diversity}\n')
        file.write(f'Evaluated Variables = {len(df_evaluated)}\n')
        file.write(f'Excluded Single-Class Variables = {len(df_summary) - len(df_evaluated)}\n')
    
    df_summary.to_csv(save_path + '/class_diversity_summary.csv', index = False)

    df_summary['identifier'] = df_summary['Original_table_name'] + ' - ' + df_summary['Variable_name']
    with open(save_path + '/class_diversity_detail.txt', 'w', encoding = 'utf-8') as file :
        
        for current_identifier in df_summary['identifier'] :

            file.write(f'<{current_identifier}>\n')

            current_df = dict_variable_counts[current_identifier]

            for _, row in current_df.iterrows() :
                file.write(f"Class : {row['Class']}  |  Count : {row['Count']}\n")

            file.write('\n')
    
    print('<SUCCESS>')
