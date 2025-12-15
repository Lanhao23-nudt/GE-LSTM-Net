import math
import numpy as np
import h5py
from scipy.signal import butter, lfilter
import os

def Read_mat_v73(filePath, channel_name_get = False):
    with h5py.File(filePath, 'r') as f:
        # 读取 EEG数据
        eeg_data = f['Data/data'][()]  # [()] 获取全部数据
        # print("EEG 数据形状:", eeg_data.shape)

        channel_names = []
        if channel_name_get:
            # 读取 channel name
            channel_refs = f['Data/channels_notation'][()]
            # ref代表每个名字
            for ref in channel_refs[0]:
                dataset = f[ref]
                char_codes = dataset[()]
                # 将 ASCII 码转换为字符
                channel_name = ''.join([chr(code) for code in char_codes.flatten()])
                channel_names.append(channel_name)

            # print("电极名称:", channel_names)
            # print("电极数量:", len(channel_names))
        return eeg_data, channel_names

def butter_bandpass(low_freq, high_freq, fs, order=5):
    nyq = 0.5 * fs
    low = low_freq / nyq
    high = high_freq / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, low_freq, high_freq, fs, order=5):
    b, a = butter_bandpass(low_freq, high_freq, fs, order=order)
    y = lfilter(b, a, data)
    return y

def calculate_DE(saw_EEG_signal):
    variance = np.var(saw_EEG_signal, ddof=1)
    return math.log(2 * math.pi * math.e * variance) / 2

def decompose_to_DE(data, Fre_Bands):
    # sampling rate
    frequency = 200
    # samples 1416000
    samples = data.shape[0]
    # 100 samples = 1 DE
    num_mini_sample = int(samples/100)  # Mini-Sample, 100 denotes 0.5s
    channels = data.shape[1]
    # init DE [141600, 17, 5]
    DE_feature = np.empty([channels, Fre_Bands, num_mini_sample])

    temp_de = np.empty([0, num_mini_sample])

    if Fre_Bands==5:
        Fre_Bands_Filter = [(1,4), (4,8), (8,14), (14,31), (31,51)]
    elif Fre_Bands==10:
        Fre_Bands_Filter = [(1,6), (6,11), (11,16), (16,21), (21,26), (26,31), (31,36), (36,41), (41,46), (46,51)]
    elif Fre_Bands==25:
        Fre_Bands_Filter = [(1, 3), (3, 5), (5, 7), (7, 9), (9, 11), (11, 13), (13, 15),
                           (15, 17), (17, 19), (19, 21), (21, 23), (23, 25), (25, 27),
                           (27, 29), (29, 31), (31, 33), (33, 35), (35, 37), (37, 39),
                           (39, 41), (41, 43), (43, 45), (45, 47), (47, 49), (49, 51)]

    for channel in range(channels):
        trial_signal = data[:, channel]
        P = []
        for (low, high) in Fre_Bands_Filter:
            P.append(butter_bandpass_filter(trial_signal, low, high, frequency, order=3))

        DE_list = [np.zeros(shape=[0], dtype=float) for _ in range(Fre_Bands)]
        # 计算每个频段的 DE
        for index in range(num_mini_sample):
            for i in range(Fre_Bands):  # 对于P1到P25
                DE_list[i] = np.append(DE_list[i], calculate_DE(P[i][index * 100:(index + 1) * 100]))
        temp_de = np.vstack(DE_list)
        DE_feature[channel,:,:] = temp_de
    DE_feature = DE_feature.transpose([2, 0, 1])

    return DE_feature

if __name__ == '__main__':
    rootPath = 'D:/MMV dataset/Preprocessed Data/'
    subject_numbers = list(range(1, 18))
    RSVP_1st_Session = [2,1,2,1,2, 1,2,1,2,1, 2,1,2,1,2, 1,1,1]
    # subject18 session 1被排除在外，因为没有满足两小时的实验，只取了被试1到17

    Fre_Bands = 5
    DE_feature_Mini = np.empty([0, 62, Fre_Bands])

    for i in range(len(subject_numbers)):
        subject = subject_numbers[i]
        Session = RSVP_1st_Session[i]
        print(f'processing subject-{subject:02d}')
        filename = f"subject-{subject:02d}/session-{Session:02d}/sub-{subject:02d}_sess-{Session:02d}_blk-02_eeg.mat"
        filePath = os.path.join(rootPath, filename)

        eeg_data, channel_names = Read_mat_v73(filePath)
        # print(eeg_data.shape)
        # print(channel_names)
        DE_feature = decompose_to_DE(eeg_data, Fre_Bands)
        DE_feature_Mini = np.vstack([DE_feature_Mini, DE_feature])

    DE_feature_Segment = np.zeros((1800*17, 8, 62, Fre_Bands))  # 1800 per subjects
    for i in range(1800*17):
        for j in range(8):
            DE_feature_Segment[i, j, :, :] = DE_feature_Mini[i * 8 + j, :, :]
    os.makedirs("./processedData_MMV", exist_ok=True)
    # np.save(f"./processedData/data_lstm_{Fre_Bands}.npy", DE_feature_Segment)
    # np.save(f"./processedData_MMV/sub10_ses1_{Fre_Bands}.npy", DE_feature_Segment)
    np.save(f"./processedData_MMV/data_17sub_DE_{Fre_Bands}bands.npy", DE_feature_Segment)