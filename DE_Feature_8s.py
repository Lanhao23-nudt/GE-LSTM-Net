import math
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, lfilter
import os

'''
file name: DE_Feature_8s
input: the path of raw EEG file in SEED-VIG dataset

output: the DE_Feature_8s of all subjects
'''

# step1: input raw data
# step2: decompose frequency bands
# step3: calculate DE
# step4: stack them into 3D featrue


def butter_bandpass(low_freq, high_freq, fs, order=5):
    nyq = 0.5 * fs
    low = low_freq / nyq
    high = high_freq / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


# calculate DE
def calculate_DE(saw_EEG_signal):
    variance = np.var(saw_EEG_signal, ddof=1)
    return math.log(2 * math.pi * math.e * variance) / 2


# filter for 5 frequency bands
def butter_bandpass_filter(data, low_freq, high_freq, fs, order=5):
    b, a = butter_bandpass(low_freq, high_freq, fs, order=order)
    y = lfilter(b, a, data)
    return y


def decompose_to_DE(file, Fre_Bands):
    # read data  sample * channel [1416000, 17]
    data = loadmat(file)['EEG']['data'][0, 0]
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
    # Fill in your SEED-VIG dataset path
    filePath = './Raw_data/'
    dataName = ['1_20151124_noon_2.mat', '2_20151106_noon.mat', '3_20151024_noon.mat', '4_20151105_noon.mat',
                '4_20151107_noon.mat', '5_20141108_noon.mat', '5_20151012_night.mat', '6_20151121_noon.mat',
                '7_20151015_night.mat', '8_20151022_noon.mat', '9_20151017_night.mat', '10_20151125_noon.mat',
                '11_20151024_night.mat', '12_20150928_noon.mat', '13_20150929_noon.mat', '14_20151014_night.mat',
                '15_20151126_night.mat', '16_20151128_night.mat', '17_20150925_noon.mat', '18_20150926_noon.mat',
                '19_20151114_noon.mat', '20_20151129_night.mat', '21_20151016_noon.mat']

    Fre_Bands = 25
    DE_feature_Mini = np.empty([0, 17, Fre_Bands])

    for i in range(len(dataName)):
        dataFile = filePath + dataName[i]
        print('processing {}'.format(dataName[i]))
        # every subject DE feature
        DE_feature = decompose_to_DE(dataFile, Fre_Bands)
        # all subjects
        DE_feature_Mini = np.vstack([DE_feature_Mini, DE_feature])

    DE_feature_Segment = np.zeros((20355, 16, 17, Fre_Bands))  # 20355 is the num of the segment-sample; 16 denotes 8s
    for i in range(20355):
        for j in range(16):
            DE_feature_Segment[i, j, :, :] = DE_feature_Mini[i*16 + j, :, :]

    # save .npy file
    os.makedirs("./processedData", exist_ok=True)
    # np.save(f"./processedData/data_lstm_{Fre_Bands}.npy", DE_feature_Segment)
    np.save(f"./processedData/data_lstm_{Fre_Bands}_2.npy", DE_feature_Segment)


