from common import plot_single_group

# ======== 数据配置 ========
dataset_names = ['heart', 'wisconsin', 'pima', 'shuttle']
titles = ['D2', 'D5', 'D6', 'D25']
file_names = ['heart_3_X_train_res_ds.csv', 'wisconsin_5_X_train_res_ds.csv', 'pima_4_X_train_res_ds.csv',
              'shuttle-2-vs-5_3_X_train_res_dg.csv']
root_path = "C:\\Users\\sc_zh\\Desktop\\演化计算\\GP-SMOTE-R1\\synthetic_data\\ds和dg\\"
save_dir = "./results/"

# 可信度 T(5)（仅 D5/D6 在底部居中显示）
trustworthiness = {'D5': 0.9767, 'D6': 0.9789}

plot_single_group(
    dataset_names, titles, file_names, root_path, save_dir,
    suffix="dg",
    legend_rule=lambda t: t in ('D5', 'D6'),
    trustworthiness=trustworthiness,
    legend_loc="lower left",
)
