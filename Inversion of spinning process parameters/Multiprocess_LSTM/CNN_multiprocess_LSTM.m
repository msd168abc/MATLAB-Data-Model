%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(129);

% 导入数据
data = xlsread('条干CV3.xlsx');

% 划分训练集/测试集
features = data(:, 1:end-1);   
labels = data(:, end);  % 最后一列为标签
num_samples = size(features, 1); 
num_train = round(0.98 * num_samples);

% 随机抽取训练集
idx = randperm(num_samples, num_train);
in_train = features(idx, :);
out_train = labels(idx, :);

% 余下补集作为测试集
idx_test = setdiff(1:num_samples, idx);
in_test = features(idx_test, :);  
out_test = labels(idx_test, :);

% 数据标准化
[input_train, ps1] = mapminmax(in_train', 0,1);
input_test = mapminmax('apply',in_test', ps1);

[output_train, ps2] = mapminmax(out_train', 0,1);
output_test = mapminmax('apply', out_test', ps2);

max_in_test = max(in_test);


%% CNN预测
% CNN数据准备
features_train = input_train(1:14, :); % 原棉纤维特征
features_test = input_test(1:14, :);

process_params_train = input_train(15:19, :); % 工序工艺参数
process_params_test = input_test(15:19, :);

% 数据转换成4D张量格式 - 特征数，长度，宽度，训练/测试样本数
features_input_train_D = double(reshape(features_train, size(features_train, 1), 1, 1,...
    size(features_train, 2)));
features_input_test_D  = double(reshape(features_test, size(features_test, 1), 1, 1,...
    size(features_test, 2)));

% 搭建CNN网络
cnn_layers = [
    imageInputLayer([size(features_train, 1) 1 1],'Name','input')

    convolution2dLayer([3  1], 8, 'Name','conv1','Padding','same')
    batchNormalizationLayer('Name','batchnorm')
    reluLayer('Name','relu1')
    maxPooling2dLayer([3 1],'Stride', 2)
    
    fullyConnectedLayer(15,'Name','hidden_fc')
    reluLayer('Name','relu4')
    fullyConnectedLayer(size(output_train, 1),'Name','fc')
    regressionLayer('Name','regressionoutput')
    ];

disp('CNN网络层信息:')
disp(cnn_layers)
analyzeNetwork(cnn_layers)

% 训练CNN网络
cnn_net = trainNetwork(features_input_train_D, output_train', cnn_layers,...
    trainingOptions('adam', 'MiniBatchSize', 128,'MaxEpochs', 100,...
    'InitialLearnRate', 0.01,'LearnRateSchedule','piecewise',...
    'LearnRateDropFactor' , 0.2,'LearnRateDropPeriod', 50,...
    'L2Regularization', 0.001, 'GradientThreshold', 1,...
    'Plots','training-progress','Verbose',false));

% CNN预测
cnn_pred = predict(cnn_net,features_input_test_D);
CNN_pred = mapminmax('reverse', cnn_pred, ps2);

% 打印预测误差
CNN_rmse = sqrt(mean((out_test - CNN_pred).^2));
disp(['CNN根均方误差(RMSE)：', num2str(CNN_rmse)]);
CNN_mae = mean(abs(out_test - CNN_pred));
disp(['CNN平均绝对误差（MAE）：',num2str(CNN_mae)])
CNN_mre = mean(abs((out_test - CNN_pred)./out_test));
disp(['CNN平均相对误差（MRE）：',num2str(CNN_mre*100),'%'])
CNN_error = abs((CNN_pred - out_test)./out_test);
CNN_corr_coefficient = corrcoef(out_test, CNN_pred);
CNN_r = CNN_corr_coefficient(1, 2);
disp(['CNN相关系数（r）：', num2str(CNN_r)]);

% 提取CNN特征
featureLayer = numel(cnn_net.Layers)-2;
disp(['提取的CNN特征层: ', num2str(featureLayer)])
best_features_train = activations(cnn_net, features_input_train_D, featureLayer, 'OutputAs', 'rows');
best_features_test = activations(cnn_net, features_input_test_D, featureLayer, 'OutputAs', 'rows');
best_features_train = double(best_features_train)';
best_features_test = double(best_features_test)';

%% LSTM多工序质量预测(p1,p2,...,t1,...,tn)
% 工序数量
processes = 6;
XTrain = cell(1, processes);
YTrain = cell(1, processes);
XTest = cell(1, processes);
YTest = cell(1, processes);

XTrain{1} = [best_features_train; zeros(size(process_params_train, 1), size(process_params_train, 2))];
XTest{1} = [best_features_test; zeros(size(process_params_test, 1), size(process_params_test, 2))];

for i = 2:processes
    XTrain{i} = [best_features_train; process_params_train(1:i-1, :); zeros(size(process_params_train, 1)-i+1, size(process_params_train, 2))]; 
    XTest{i} = [best_features_test; process_params_test(1:i-1, :); zeros(size(process_params_test, 1)-i+1, size(process_params_test, 2))];
end

for i = 1:processes
    YTrain{i} = output_train;
end

num_inchannels = size(XTrain{1}, 1); % 输入通道数
num_outchannels = size(YTrain{1}, 1); % 输出通道数

% 搭建LSTM网络
lstm_layers = [
    sequenceInputLayer(num_inchannels,'Name','input')
    lstmLayer(200, 'Name','lstm','OutputMode', 'sequence')
    dropoutLayer(0.2,'Name','drop')
    reluLayer('name','relu')
    fullyConnectedLayer(num_outchannels,'Name','fc')
    regressionLayer('Name','regressionoutput')
];

disp('LSTM网络层信息:')
disp(lstm_layers)
analyzeNetwork(lstm_layers)

% 训练LSTM网络
lstm_net = trainNetwork(XTrain, YTrain, lstm_layers,...
    trainingOptions('adam','MaxEpochs', 160,...
    'InitialLearnRate', 0.005,'LearnRateSchedule','piecewise',...
    'LearnRateDropFactor' , 0.5,'LearnRateDropPeriod', 80,...
    'L2Regularization', 0.001, 'GradientThreshold', 1,...
    'Plots','training-progress','Verbose',false));

Pred_test = predict(lstm_net, XTest,'ExecutionEnvironment','cpu');

LSTM_test_pred = cell(1, processes);
for i = 1:processes
    LSTM_test_pred{i} = mapminmax('reverse', Pred_test{i}, ps2);
end

figure;
plot(out_test,'-.');
hold on;
for i = 1:processes
    plot(LSTM_test_pred{i});
end
legend('Actual Values','Process1','Process2','Process3','Process4','Process5','Process6');
