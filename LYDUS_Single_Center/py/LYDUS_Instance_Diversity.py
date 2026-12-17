import os
import yaml
import argparse
import pandas as pd

def _calculation(instance_values):
    # instance_values: number of records per instance (patient) for one class value
    filtered_values = [value for value in instance_values if pd.notnull(value) and value != 0]
    k = len(filtered_values)
    total_num = sum(filtered_values)

    # Instance diversity = normalized Gini-Simpson: (1 - sum p_i^2) / (1 - 1/K)
    #   p_i = records of patient i / total records, K = number of patients
    #   -> how evenly the records are spread over patients, 0-100 regardless of K;
    #      a single patient has no evenness to measure -> NaN, excluded from the weighted average
    if k <= 1 :
        return float('nan'), k, total_num
    simpson_diversity = sum((count / total_num)**2 for count in filtered_values)
    instance_diversity = (1 - simpson_diversity) / (1 - 1 / k)

    return round(instance_diversity * 100, 2), k, total_num

def _calculate_class_instance_counts(class_values, instance_values):
    df = pd.DataFrame({"Class": class_values, "Instance": instance_values})
    class_instance_counts = df.groupby(["Class", "Instance"]).size().reset_index(name="Instance_Count")
    class_counts = df.groupby("Class").size().reset_index(name="Total_Count")
    
    weighted_instance_diversities = []
    evaluated_items = 0  # records of values with 2+ patients (single-patient values are excluded from the average)

    results_data = []

    for _, row in class_counts.iterrows():
        class_value = row["Class"]
        total_count = row["Total_Count"]
        instance_diversity, patient_num, _ = _calculation(
            class_instance_counts[class_instance_counts["Class"] == class_value]["Instance_Count"]
        )
        results_data.append({
            'Original_table_name': class_value[0],
            'Variable_name': class_value[1],
            'Value' : class_value[2],
            'Total Number of Data': total_count,
            'Number of Patients': patient_num,
            'Instance Diversity (%)': instance_diversity
        })
        if pd.notna(instance_diversity) :
            weighted_instance_diversities.append(instance_diversity * total_count)
            evaluated_items += total_count

    results_df = pd.DataFrame(results_data)

    weighted_avg_instance_diversity = round(sum(weighted_instance_diversities) / evaluated_items, 2) if evaluated_items else float('nan')

    return results_df, weighted_avg_instance_diversity
    
def get_instance_diversity(quiq:pd.DataFrame):

    df = quiq.copy()
    df['Variable_name'] = df['Variable_name'].astype(str)
    df['Mapping_info_1'] = df['Mapping_info_1'].astype(str)
    df['Mapping_info_2'] = df['Mapping_info_2'].astype(str)
    df['Is_categorical'] = pd.to_numeric(df['Is_categorical'], errors = 'coerce')
     
    df0 = df[df['Mapping_info_1'].str.contains('event', case = False, na = False)]
    df1 = df[df['Mapping_info_1'].str.contains('diagnosis', case = False, na = False)]
    df2 = df[df['Mapping_info_1'].str.contains('prescription', case = False, na = False) & df['Mapping_info_2'].str.contains('prescription_name', case = False, na = False)]  # drug names only (prescription_info excluded)
    df3 = df[df['Mapping_info_1'].str.contains('procedure', case = False, na = False) & ~df['Mapping_info_2'].str.contains('procedure_info', case = False, na = False)]  # procedure names only: Mapping_info_2 'procedure_info' (quantity, performed flag ...) excluded, like prescription_info
    df = pd.concat([df0, df1, df2, df3], axis = 0)
    
    df = df[df['Is_categorical'] == 1]
    
    df_filtered = df.dropna(subset = ['Patient_id', 'Variable_name', 'Value'])
    
    df_filtered['ClassKey'] = list(zip(df_filtered['Original_table_name'], df_filtered['Variable_name'], df_filtered['Value']))

    class_values = df_filtered['ClassKey']
    instance_values = df_filtered['Patient_id']

    results_df, weighted_avg_instance_diversity = _calculate_class_instance_counts(class_values, instance_values)

    return results_df, weighted_avg_instance_diversity

if __name__ == '__main__' :
    print('<LYDUS - Instance Diversity>\n')
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type = str)
    args = parser.parse_args()
    
    with open(args.config, 'r', encoding = 'utf-8') as file :
        config = yaml.safe_load(file)
        
    quiq_path = config.get('quiq_path')
    quiq = pd.read_csv(quiq_path, keep_default_na = False, na_values = [''])
    save_path = config.get('save_path')
    os.makedirs(save_path, exist_ok = True)
    
    df_results, weighted_avg_instance_diversity = get_instance_diversity(quiq)

    with open(save_path + '/instance_diversity_total.txt', 'w', encoding = 'utf-8') as file :
        file.write(f'Weighted Instance Diversity (%) = {weighted_avg_instance_diversity}\n')
        n_excluded = int(df_results['Instance Diversity (%)'].isna().sum())
        file.write(f'Evaluated Values = {len(df_results) - n_excluded}\n')
        file.write(f'Excluded Single-Patient Values = {n_excluded}\n')
    
    df_results.to_csv(save_path + '/instance_diversity_summary.csv', index = False)
    
    print('<SUCCESS>')
