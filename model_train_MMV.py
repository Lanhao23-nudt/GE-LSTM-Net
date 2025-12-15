# from GE_LSTM_Net_MMV import *
from GE_LSTM_Net_MMV import *
from toolbox import *
import warnings
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import StepLR
import numpy as np
import time
import os
import sys
warnings.filterwarnings("ignore")
# torch.cuda.manual_seed_all(522803)
# torch.manual_seed(522803)
# SEED = [522803, 26551, 27558, 951786, 728915 ,339758]
# SEED = [142858, 272111, 319728, 877569, 340136, 339965]
# file = open(f'output/output__{int(time.time())}.txt', 'w')
# sys.stdout = file
SEED = [27558, 319728, 340136, 876688, 877569]  # 27558, 319728, 340136, 876688, 877569

total_ACC = []
total_Kappa = []
total_F1_score = []
total_Recall = []
total_Precision = []
total_RMSE = []
total_Corr = []
total_runname = []
for seed in SEED:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    learningRate = 3e-4  # 3e-4
    # batch_size
    batch_size = 150
    # 随机数种子
    dataloader_seed = 20
    # 使用gpu
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)

    epoch = 300
    Net_type = 'MMV_GE_LSTM'
    Fre_num = 10

    Log_record = Result_record(Net_type, Fre_num, seed, batch_size, epoch)
    Log_record.start()
    ### 1.数据集 ###
    data = np.load('/openbayes/input/input0/processedData_MMV/DE_data_MMV_17sub.npy')  # raw data
    # data = np.load('./processedData_MMv/sub10_ses01_10.npy')
    label = np.load('/openbayes/input/input0/processedData_MMV/label_4s_MMV.npy')

    data = torch.FloatTensor(data)
    label = torch.FloatTensor(label)

    # data = data.unsqueeze(1)
    print(data.shape)
    print(label.shape)

    # data_enhance = Data_Enhance(0.5,1)
    # data, linear_lenth = data_enhance.enhance_data(data)
    # print("The size of enhanced data：", data.shape)
    # Record total step and loss
    total_train_step = 0
    total_test_step = 0
    total_train_loss = 0
    total_test_loss = 0

    # Record the best accuracy of 5 folds
    Best_Accuracy = []
    Best_precision = []
    Best_recall = []
    Best_f1_scores = []
    Best_kappa = []
    Best_rmse = []
    Best_cor = []
    Best_confusion_matrix = []

    Best_precision_test = []
    Best_recall_test = []
    Best_f1_scores_test = []
    Best_kappa_test = []
    Best_rmse_test = []
    Best_cor_test = []

    # run_name = f"Log_{int(time.time())}:"+Net_type
    run_name = f"Log_{int(time.time())}"
    print(run_name)
    # Record the start time of calculation
    start_time = time.time()
    for n in range(5):  # 5折验证，依次实验
        train_dataloader, test_dataloader, train_lenth, test_lenth = myDataset_5cv(data, label, batch_size, n,
                                                                                   dataloader_seed)
        Write = SummaryWriter(Log_record.filename+f"/{run_name}/Fold_{n}")
        # save highest accuracy model.pth
        acc_low = 0.7
        precision_low = 0
        recall_low = 0
        f1_scores_low = 0
        kappa_low = 0
        rmse_min = 1
        corr_max = 0

        precision_test = 0
        recall_test = 0
        f1_test = 0
        kappa_test = 0
        rmse_test = 1
        corr_test = 0

        confusion_matrix = []

        # model
        # myModel = GE_LSTM_Net(eletrode_num=62, segment_num=8, Fre_num=10)
        myModel = GE_LSTM_Net(eletrode_num=62, segment_num=8, Fre_num=10)
        myModel = myModel.to(device)
        # loss function
        loss_fn = torch.nn.MSELoss()
        # optimizer
        # learningRate = 3e-4
        optimizer = torch.optim.AdamW(myModel.parameters(), lr=learningRate, weight_decay=0.02)  # AdamW
        # optimizer = torch.optim.Adam(myModel.parameters(), lr=0.01)
        # scheduler = StepLR(optimizer, step_size=30, gamma=0.5)
        # Record total step and loss

        total_train_step = 0
        total_test_step = 0

        print('This is ', n, 'Fold:')
        for i in range(epoch):
            print("--------------The {}th epoch of training starts------------".format(i + 1))
            total_train_loss = 0
            total_train_acc = 0
            ### 1.TRAIN ###
            for data_fold in train_dataloader:
                x, y = data_fold
                x = x.to(device)
                y = y.to(device)
                # ignore attention output when training
                outputs = myModel(x)
                train_loss = loss_fn(outputs, y)
                # Calculate accuracy by toolbox.label_2class
                label_train = label_2class(y)
                label_train_pred = label_2class(outputs)
                total_train_acc += accuracy_score(label_train, label_train_pred) * len(y)  # 统计accuracy加权
                # Gradient update
                optimizer.zero_grad()
                train_loss.backward()
                optimizer.step()  # 更新参数
                # Calculate loss
                total_train_loss = total_train_loss + train_loss.item() * len(y)
                total_train_step = total_train_step + 1
                # if total_train_step % 10 == 0:
                #     print("train step：{}，train average loss：{:.6f}".format(total_train_step,
                #                                                            total_train_loss / len(train_dataloader)))
            print("train average loss：{:.6f}".format(total_train_loss / train_lenth))
            # print("train average accuracy: {:.4f}%".format(100.0 * (total_train_acc / train_lenth)))

            ### 2.TEST ###
            total_test_acc = 0
            total_test_loss = 0
            r2 = 0
            predict = []
            label_y = []
            attentionGraph = torch.Tensor()
            with torch.no_grad():
                for data_fold in test_dataloader:
                    testx, testy = data_fold
                    testx = testx.to(device)
                    testy = testy.to(device)
                    outputs = myModel(testx)
                    # 准备计算RMSE和COR
                    predict.append(outputs.cpu().detach().numpy())
                    label_y.append(testy.cpu().detach().numpy())

                    # 计算损失
                    test_loss = loss_fn(outputs, testy)
                    total_test_loss = total_test_loss + test_loss.item() * len(testy)

            # print("test average loss:{:.6f}".format(total_test_loss / test_lenth))
            predict = np.concatenate(predict)
            label_y = np.concatenate(label_y)
            class_predic = label_2class(predict)
            class_label = label_2class(label_y)
            conf, acc, pre, recall, f1, kappa = myEvaluate(class_predic, class_label)

            print("test average accuracy:{:.4f}%".format(100.0 * acc))

            # Calculate RMSE and COR
            rmse, corr = calculate_RMSE_COR(label_y, predict)
            print("test RMSE: ", rmse)
            # print("test corr: ", corr)

            Write.add_scalars("loss",
                              {'train_loss': total_train_loss / train_lenth,
                               'test_loss': total_test_loss / test_lenth}, i + 1)  # 可视化表、线图
            Write.add_scalars("accuracy",
                              {'train_acc': 100.0 * total_train_acc / train_lenth,
                               'test_acc': 100.0 * acc}, i + 1)
            Write.add_scalar("RMSE", rmse, i + 1)
            Write.add_scalar("corr", corr, i + 1)

            #  If test accuracy more than the acc_low, save the model.pth
            if (acc) > acc_low:
                acc_low = acc
                confusion_matrix = conf
                os.makedirs(Log_record.filename+'/pth', exist_ok=True)
                torch.save(myModel.state_dict(), Log_record.filename+f'/pth/model_fold_{n}.pth')
                precision_test = pre
                recall_test = recall
                f1_test = f1
                kappa_test = kappa
                rmse_test = rmse
                corr_test = corr

            if pre > precision_low:
                precision_low = pre
            if recall > recall_low:
                recall_low = recall
            if f1 > f1_scores_low:
                f1_scores_low = f1
            if kappa > kappa_low:
                kappa_low = kappa
            if rmse < rmse_min:
                rmse_min = rmse
            if corr > corr_max:
                corr_max = corr
        Write.close()
        Best_confusion_matrix.append(confusion_matrix)
        Best_Accuracy.append(acc_low)
        Best_precision.append(precision_low)
        Best_recall.append(recall_low)
        Best_f1_scores.append(f1_scores_low)
        Best_kappa.append(kappa_low)
        Best_rmse.append(rmse_min)
        Best_cor.append(corr_max)

        Best_precision_test.append(precision_test)
        Best_recall_test.append(recall_test)
        Best_f1_scores_test.append(f1_test)
        Best_kappa_test.append(kappa_test)
        Best_rmse_test.append(rmse_test)
        Best_cor_test.append(corr_test)
        print("This {}th".format(n), "fold's highest accuracy is: ", acc_low)
        # print()
        print("This {}th".format(n), "fold's lowest RMSE is: ", rmse_min)
        print("This {}th".format(n), "fold's highest Corr is: ", corr_max)

    # Record the end time of calculation
    end_time = time.time()
    calculating_time = end_time - start_time
    print("Training time：", calculating_time, "s")
    Log_record.write_info(Best_confusion_matrix,Best_Accuracy,Best_precision,Best_recall,Best_f1_scores,Best_kappa,Best_rmse,Best_cor,calculating_time, \
                          Best_precision_test, Best_recall_test, Best_f1_scores_test, Best_kappa_test, Best_rmse_test, Best_cor_test, run_name)

    print('The highest accuracy of 5 folds: ', Best_Accuracy)
    print("The lowest RMSE of 5 folds: ", Best_rmse)
    print("The highest Corr of 5 folds: ", Best_cor)
    # os.makedirs(f'./acc/{run_name}', exist_ok=True)
    # np.save(f'./acc/{run_name}/Acc_F5_Lstm.npy', Best_Accuracy)
    # np.save(f'./acc/{run_name}/rmse_F5_Lstm.npy', Best_rmse)
    # np.save(f'./acc/{run_name}/Corr_F5_Lstm.npy', Best_cor)
    total_ACC.append(Best_Accuracy)
    total_Kappa.append(Best_kappa_test)
    total_F1_score.append(Best_f1_scores_test)
    total_Recall.append(Best_recall_test)
    total_Precision.append(Best_precision_test)
    total_RMSE.append(Best_rmse)
    total_Corr.append(Best_cor)
    total_runname.append(run_name)
Log_record.Write_last_Result(total_ACC, total_Kappa, total_F1_score, total_Recall, total_Precision, total_RMSE, total_Corr)
print('All accuracy results is: ', total_ACC)
print('All RMSE results is: ', total_RMSE)
print('All Corr results is: ', total_Corr)
print('All log runname is: ', total_runname)

# os.system("/usr/bin/shutdown")
# sys.stdout = sys.__stdout__
# file.close()