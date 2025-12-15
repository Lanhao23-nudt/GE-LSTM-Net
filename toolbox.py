import torch
import torch.utils.data as Data
from torch.utils.data import DataLoader
from sklearn.metrics import cohen_kappa_score, confusion_matrix, classification_report, accuracy_score, precision_score, \
    recall_score, f1_score, roc_auc_score
import random
import numpy as np
import os


# This is toolbox
# There are some function:
# 1.label_2class
# 2.myEvaluate
# 3.myDataset_5cv
# 4.myDataset_5cv_validation

# description: Convert list of raw or predicted labels to two-class, default threshold is 0.35 in SEED-VIG and paper
# input: List[int]
# output: List[int]
def label_2class(a):
    label_2classes = []
    # a = torch.squeeze(a)
    for i in range(0, len(a)):
        if a[i] < .35:
            label_2classes.append(0)
        else:
            label_2classes.append(1)
    return label_2classes


# description: Evaluate the performance of the saved model
# input: List[int], List[int] (true label and predicted label)
# output: Confusion matrix, Accuracy, Report, Precision, Recall, F1-score, Kappa
def myEvaluate(true, pred):
    if len(true) != len(pred):
        return False
    else:
        conf = confusion_matrix(true, pred)
        acc = accuracy_score(true, pred)
        # report = classification_report(true, pred, target_names=['Awake', 'Fatigue'])
        pre = precision_score(true, pred)
        recall = recall_score(true, pred)
        f1 = 2 * (pre * recall) / (pre + recall)
        kappa = cohen_kappa_score(true, pred)
    # return conf, acc, report, pre, recall, f1, kappa
    return conf, acc, pre, recall, f1, kappa


def calculate_RMSE_COR(label_y, predict):
    rmse = np.sqrt(np.mean((predict - label_y) ** 2))
    corr = np.corrcoef(np.squeeze(predict), np.squeeze(label_y))
    corr = corr[0, 1]
    return rmse, corr


# description: 5-fold cross validation
# input: data, label, batch_size n:return fold, seed:random seed
# output: train_dataloader, test_dataloader
def myDataset_5cv(data, label, batch_size, n, seed):
    lenth = data.shape[0]
    a = lenth // 5
    index = []
    for i in range(lenth):
        index.append(i)
    random.seed(seed)
    random.shuffle(index)
    index_1 = index[0:a]
    index_2 = index[a:2 * a]
    index_3 = index[2 * a:3 * a]
    index_4 = index[3 * a:4 * a]
    index_5 = index[4 * a:-1]
    if n == 0:
        train_index = index_2 + index_3 + index_4 + index_5
        test_index = index_1
    if n == 1:
        train_index = index_1 + index_3 + index_4 + index_5
        test_index = index_2
    if n == 2:
        train_index = index_1 + index_2 + index_4 + index_5
        test_index = index_3
    if n == 3:
        train_index = index_1 + index_2 + index_3 + index_5
        test_index = index_4
    if n == 4:
        train_index = index_1 + index_2 + index_3 + index_4
        test_index = index_5

    X_train, X_test = data[train_index], data[test_index]
    y_train, y_test = label[train_index], label[test_index]
    train_dataloader = DataLoader(Data.TensorDataset(X_train, y_train), batch_size=batch_size)
    test_dataloader = DataLoader(Data.TensorDataset(X_test, y_test), batch_size=batch_size)
    return train_dataloader, test_dataloader, len(y_train), len(y_test)


# description: 5-fold cross validation only use test data for evaluating models
# input: data, label, n:return fold, seed:random seed
# output: X_test, y_test
def myDataset_5cv_validation(data, label, n, seed):
    lenth = data.shape[0]
    a = lenth // 5
    index = []
    for i in range(lenth):
        index.append(i)
    random.seed(seed)
    random.shuffle(index)
    index_1 = index[0:a]
    index_2 = index[a:2 * a]
    index_3 = index[2 * a:3 * a]
    index_4 = index[3 * a:4 * a]
    index_5 = index[4 * a:-1]
    if n == 0:
        train_index = index_2 + index_3 + index_4 + index_5
        test_index = index_1
    if n == 1:
        train_index = index_1 + index_3 + index_4 + index_5
        test_index = index_2
    if n == 2:
        train_index = index_1 + index_2 + index_4 + index_5
        test_index = index_3
    if n == 3:
        train_index = index_1 + index_2 + index_3 + index_5
        test_index = index_4
    if n == 4:
        train_index = index_1 + index_2 + index_3 + index_4
        test_index = index_5

    X_train, X_test = data[train_index], data[test_index]
    y_train, y_test = label[train_index], label[test_index]
    return X_test, y_test


class Result_record:
    def __init__(self, Net_type, Fre_num, Seed, batch_size, epoch):
        self.Net_type = Net_type
        self.Fre_num = Fre_num
        self.Seed = Seed
        self.batch_size = batch_size
        self.epoch = epoch
        self.filename = f"{self.Net_type}-{self.Fre_num}-{self.Seed}"
        self.filename_Result = f"{self.Net_type}-{self.Fre_num}"

    def start(self):
        # filename = f"{self.Net_type}_{self.Fre_num}_{self.Seed}.txt"
        os.makedirs(self.filename, exist_ok=True)
        information = [
            f"Net::{self.Net_type}\n",
            f"Fre_num:{self.Fre_num}\n",
            f"SEED:{self.Seed}：\n",
            f"Batch_size:{self.batch_size}\n",
            f"Epoch:{self.epoch}\n",
        ]
        with open(self.filename + '/' + self.filename + ".txt", "w", encoding="utf-8") as file:
            file.writelines(information)

    def write_info(self, confusion_matrix, acc, pre, recall, f1, kappa, rmse, corr, calculating_time, \
                   pre_test, recall_test, f1_test, kappa_test, rmse_test, corr_test, run_name):
        # 准备要写入的信息
        confusion_matrix = np.array(confusion_matrix)
        information = [
            f"Result of 5 folds' experiments\n",
            f"confusion matrics when best accuracy:\n{confusion_matrix}\n"

            f"acc:\n{acc}\n{np.mean(acc):.3f}±{np.std(acc):.3f}\n\n",

            f"kappa:\n{kappa}\n{np.mean(kappa):.3f}±{np.std(kappa):.3f}\n",
            f"kappa_test:\n{kappa_test}\n{np.mean(kappa_test):.3f}±{np.std(kappa_test):.3f}\n\n",

            f"f1-scores:\n{f1}\n{np.mean(f1):.3f}±{np.std(f1):.3f}\n",
            f"f1_test:\n{f1_test}\n{np.mean(f1_test):.3f}±{np.std(f1_test):.3f}\n\n",

            f"Recall:\n{recall}\n{np.mean(recall):.3f}±{np.std(recall):.3f}\n",
            f"recall_test:\n{recall_test}\n{np.mean(recall_test):.3f}±{np.std(recall_test):.3f}\n\n",

            f"precision:\n{pre}\n{np.mean(pre):.3f}±{np.std(pre):.3f}\n",
            f"precesion_test:\n{pre_test}\n{np.mean(pre_test):.3f}±{np.std(pre_test):.3f}\n\n",

            f"rmse:\n{rmse}\n{np.mean(rmse):.3f}±{np.std(rmse):.3f}\n",
            f"rmse_test:\n{rmse_test}\n{np.mean(rmse_test):.3f}±{np.std(rmse_test):.3f}\n\n",

            f"corr:\n{corr}\n{np.mean(corr):.3f}±{np.std(corr):.3f}\n",
            f"corr_test:\n{corr_test}\n{np.mean(corr_test):.3f}±{np.std(corr_test):.3f}\n\n",

            f"Log run_name:{run_name}\n",
            f"calculating_time:{calculating_time}\n",
        ]
        # 创建并写入 TXT 文件
        with open(self.filename + '/' + self.filename + ".txt", "a", encoding="utf-8") as file:
            file.writelines(information)

    def Write_last_Result(self, Acc, Kappa, F1_score, Recall, Precision, Rmse, Corr):
        information = [
            f"Average result of all Seeds\n",
            f"acc:\n{np.round(np.mean(Acc, axis=1), 3)}\n{np.round(np.std(Acc, axis=1), 3)}\n"
            f"{np.mean(np.mean(Acc, axis=1)):.3f}±{np.mean(np.std(Acc, axis=1)):.3f}\n\n",

            f"kappa:\n{np.round(np.mean(Kappa, axis=1), 3)}\n{np.round(np.std(Kappa, axis=1), 3)}\n"
            f"{np.mean(np.mean(Kappa, axis=1)):.3f}±{np.mean(np.std(Kappa, axis=1)):.3f}\n\n",

            f"f1-scores:\n{np.round(np.mean(F1_score, axis=1), 3)}\n{np.round(np.std(F1_score, axis=1), 3)}\n"
            f"{np.mean(np.mean(F1_score, axis=1)):.3f}±{np.mean(np.std(F1_score, axis=1)):.3f}\n\n",

            f"Recall:\n{np.round(np.mean(Recall, axis=1), 3)}\n{np.round(np.std(Recall, axis=1), 3)}\n"
            f"{np.mean(np.mean(Recall, axis=1)):.3f}±{np.mean(np.std(Recall, axis=1)):.3f}\n\n",

            f"precision:\n{np.round(np.mean(Precision, axis=1), 3)}\n{np.round(np.std(Precision, axis=1), 3)}"
            f"\n{np.mean(np.mean(Precision, axis=1)):.3f}±{np.mean(np.std(Precision, axis=1)):.3f}\n\n",

            f"rmse:\n{np.round(np.mean(Rmse, axis=1), 3)}\n{np.round(np.std(Rmse, axis=1), 3)}\n"
            f"{np.mean(np.mean(Rmse, axis=1)):.3f}±{np.mean(np.std(Rmse, axis=1)):.3f}\n\n",

            f"corr:\n{np.round(np.mean(Corr, axis=1), 3)}\n{np.round(np.std(Corr, axis=1), 3)}\n"
            f"{np.mean(np.mean(Corr, axis=1)):.3f}±{np.mean(np.std(Corr, axis=1)):.3f}\n\n",
        ]
        with open(self.filename_Result + ".txt", "w", encoding="utf-8") as file:
            file.writelines(information)

        with open(self.filename_Result + "_new" + ".txt", "w", encoding="utf-8") as file:
            datalen = len(Acc)
            print("Acc:", file=file)
            Mean_All = np.round(np.mean(Acc, axis=1), 3)
            Std_All = np.round(np.std(Acc, axis=1), 3)
            for i in range(datalen):
                # print(f"seed{i}: {Mean_All[i]}±{Std_All[i]}")
                print(f"{Mean_All[i]:.3f}±{Std_All[i]:.3f}", file=file)
            print(f"Final result:{np.mean(np.mean(Acc, axis=1)):.3f}±{np.mean(np.std(Acc, axis=1)):.3f}\n", file=file)

            print("Kappa:", file=file)
            Mean_All = np.round(np.mean(Kappa, axis=1), 3)
            Std_All = np.round(np.std(Kappa, axis=1), 3)
            for i in range(datalen):
                print(f"{Mean_All[i]:.3f}±{Std_All[i]:.3f}", file=file)
            print(f"Final result:{np.mean(np.mean(Kappa, axis=1)):.3f}±{np.mean(np.std(Kappa, axis=1)):.3f}\n",
                  file=file)

            print("F1_score:", file=file)
            Mean_All = np.round(np.mean(F1_score, axis=1), 3)
            Std_All = np.round(np.std(F1_score, axis=1), 3)
            for i in range(datalen):
                print(f"{Mean_All[i]:.3f}±{Std_All[i]:.3f}", file=file)
            print(f"Final result:{np.mean(np.mean(F1_score, axis=1)):.3f}±{np.mean(np.std(F1_score, axis=1)):.3f}\n",
                  file=file)

            print("Recall:", file=file)
            Mean_All = np.round(np.mean(Recall, axis=1), 3)
            Std_All = np.round(np.std(Recall, axis=1), 3)
            for i in range(datalen):
                print(f"{Mean_All[i]:.3f}±{Std_All[i]:.3f}", file=file)
            print(f"Final result:{np.mean(np.mean(Recall, axis=1)):.3f}±{np.mean(np.std(Recall, axis=1)):.3f}\n",
                  file=file)

            print("Precision:", file=file)
            Mean_All = np.round(np.mean(Precision, axis=1), 3)
            Std_All = np.round(np.std(Precision, axis=1), 3)
            for i in range(datalen):
                print(f"{Mean_All[i]:.3f}±{Std_All[i]:.3f}", file=file)
            print(f"Final result:{np.mean(np.mean(Precision, axis=1)):.3f}±{np.mean(np.std(Precision, axis=1)):.3f}\n",
                  file=file)

            # A = 5
            # print(A, file=file)
            Rmse2 = Rmse
            print("Rmse:", file=file)
            Mean_All = np.mean(Rmse2, axis=1)
            Std_All = np.std(Rmse2, axis=1)
            for i in range(datalen):
                print(f"{Mean_All[i]:.3f}±{Std_All[i]:.3f}", file=file)
            print(f"Final result:{np.mean(np.mean(Rmse2, axis=1)):.3f}±{np.mean(np.std(Rmse2, axis=1)):.3f}\n",
                  file=file)

            print("Corr", file=file)
            Mean_All = np.round(np.mean(Corr, axis=1), 3)
            Std_All = np.round(np.std(Corr, axis=1), 3)
            for i in range(datalen):
                print(f"{Mean_All[i]:.3f}±{Std_All[i]:.3f}", file=file)
            print(f"Final result:{np.mean(np.mean(Corr, axis=1)):.3f}±{np.mean(np.std(Corr, axis=1)):.3f}\n",
                  file=file)


if __name__ == '__main__':
    # debug
    Net_type = "test"
    Fre_num = 5
    seed = 111222
    batch_size = 65
    epoch = 200
    Log_record = Result_record(Net_type, Fre_num, seed, batch_size, epoch)
    Log_record.start()

    Acc = np.random.rand(5, 5)
    Kappa = np.random.rand(5, 5)
    F1_score = np.random.rand(5, 5)
    Recall = np.random.rand(5, 5)
    Precision = np.random.rand(5, 5)
    Rmse = np.random.rand(5, 5)
    Corr = np.random.rand(5, 5)
    Log_record.Write_last_Result(Acc, Kappa, F1_score, Recall, Precision, Rmse, Corr)

    print("This is GE-LSTM-Net toolbox!")
    # precision_score()