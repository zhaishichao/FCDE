from common import plot_single_group

# ======== 数据配置 ========
dataset_names = ['heart', 'wisconsin', 'pima', 'shuttle']
titles = ['D2', 'D5', 'D6', 'D25']
file_names = ['heart_1_X_train_res_bs.csv', 'wisconsin_2_X_train_res_bs.csv', 'pima_3_X_train_res_bs.csv',
              'shuttle-2-vs-5_1_X_train_res_bs.csv']
root_path = "C:\\Users\\sc_zh\\Desktop\\演化计算\\GP-SMOTE-R1\\synthetic_data\\bs和mt\\"
save_dir = "./results/"

# 可信度 T(5)（仅 D5/D6 在底部居中显示）
trustworthiness = {'D5': 0.9895, 'D6': 0.9841}

plot_single_group(
    dataset_names, titles, file_names, root_path, save_dir,
    suffix="bs",
    legend_rule=lambda t: False,
    trustworthiness=trustworthiness,
)
