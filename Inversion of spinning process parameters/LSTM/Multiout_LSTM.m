%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(15);

% 导入数据
data = xlsread('配棉数据2.xlsx');

% 划分训练集/测试集
features = data(:, 1:end-5); % 原棉质量指标
labels = data(:, end-4:end-2); % 成纱质量指标
prices = data(:, end-1); % 原棉批号单价
stocks = data(:, end); % 原棉批号库存
num_samples = size(features, 1); 
num_train = round(0.8 * num_samples);

% 随机抽取训练集
idx = randperm(num_samples, num_train);
in_train = features(idx, :);
out_train = labels(idx, :);

% 余下补集作为测试集
idx_test = setdiff(1:num_samples, idx);
in_test = features(idx_test, :);  
out_test = labels(idx_test, :);

% 数据标准化
[input_train, ps] = mapminmax(in_train', 0,1);
input_test = mapminmax('apply',in_test', ps);

out_train1 = out_train(:,1); % 条干CV指标
[output_train1, ps1] = mapminmax(out_train1', 0,1);
out_test1 = out_test(:,1);
output_test1 = mapminmax('apply', out_test1', ps1);

out_train2 = out_train(:,2); % 单强CV指标
[output_train2, ps2] = mapminmax(out_train2', 0,1);
out_test2 = out_test(:,2);
output_test2 = mapminmax('apply', out_test2', ps2);

out_train3 = out_train(:,3); % 断裂强度指标
[output_train3, ps3] = mapminmax(out_train3', 0,1);
out_test3 = out_test(:,3);
output_test3 = mapminmax('apply', out_test3', ps3);

output_train = [output_train1; output_train2; output_train3];

%% LSTM预测
num_features = numel(input_train(:,1)); % 输入特征维度
num_labels = size(output_train, 1); % 输出标签维度

% 搭建LSTM网络
lstm_layers = [
    sequenceInputLayer(num_features,"Name","input")
    lstmLayer(128, "Name","lstm",'OutputMode', 'sequence')
    dropoutLayer(0.2,"Name","drop")
    reluLayer('name','relu')
    fullyConnectedLayer(num_labels,"Name","fc")
    regressionLayer("Name","regressionoutput")
];

disp('LSTM网络层信息:')
disp(lstm_layers)
analyzeNetwork(lstm_layers)

% 训练LSTM网络
lstm_net = trainNetwork(input_train, output_train, lstm_layers,...
    trainingOptions('adam','MaxEpochs', 200,...
    'InitialLearnRate', 0.005,'LearnRateSchedule','piecewise',...
    'LearnRateDropFactor' , 0.5,'LearnRateDropPeriod', 100,...
    'L2Regularization', 0.001, 'GradientThreshold', 1,...
    'Plots','training-progress','Verbose',false));

% 时间展开步长度
numTimeStepsTrain = numel(input_train(1,:));
numTimeStepsTest = numel(input_test(1,:));

% 单步递归预测
LSTM_Pred_train = [];
for i = 1:numTimeStepsTrain
    [lstm_net, LSTM_Pred_train(:,i)] = predictAndUpdateState(lstm_net, input_train(:,i),...
        'ExecutionEnvironment','cpu');
end

LSTM_Pred_test = [];
for i = 1:numTimeStepsTest
    [lstm_net, LSTM_Pred_test(:,i)] = predictAndUpdateState(lstm_net, input_test(:,i),...
        'ExecutionEnvironment','cpu');
end

% 预测值反归一化
lstm_pred1_train = mapminmax('reverse', LSTM_Pred_train(1,:), ps1);
lstm_pred2_train = mapminmax('reverse', LSTM_Pred_train(2,:), ps2);
lstm_pred3_train = mapminmax('reverse', LSTM_Pred_train(3,:), ps3);

lstm_pred1_test = mapminmax('reverse', LSTM_Pred_test(1,:), ps1);
lstm_pred2_test = mapminmax('reverse', LSTM_Pred_test(2,:), ps2);
lstm_pred3_test = mapminmax('reverse', LSTM_Pred_test(3,:), ps3);

% 导出LSTM网络预测数据
save('lstm_pred1_train.mat', 'lstm_pred1_train');
save('lstm_pred2_train.mat', 'lstm_pred2_train');
save('lstm_pred3_train.mat', 'lstm_pred3_train');
save('lstm_pred1_test.mat', 'lstm_pred1_test');
save('lstm_pred2_test.mat', 'lstm_pred2_test');
save('lstm_pred3_test.mat', 'lstm_pred3_test');

% 计算预测误差
mse1_lstm_train = mean((out_train1 - lstm_pred1_train').^2);
rmse1_lstm_train = sqrt(mean((out_train1 - lstm_pred1_train').^2));
mae1_lstm_train = mean(abs(out_train1 - lstm_pred1_train'));
mre1_lstm_train = mean(abs((out_train1 - lstm_pred1_train')./ out_train1));
corr1_lstm_train = corrcoef(out_train1, lstm_pred1_train');
r1_lstm_train = corr1_lstm_train(1, 2);

mse1_lstm_test = mean((out_test1 - lstm_pred1_test').^2);
rmse1_lstm_test = sqrt(mean((out_test1 - lstm_pred1_test').^2));
mae1_lstm_test = mean(abs(out_test1 - lstm_pred1_test'));
mre1_lstm_test = mean(abs((out_test1 - lstm_pred1_test')./ out_test1));
corr1_lstm_test = corrcoef(out_test1, lstm_pred1_test');
r1_lstm_test = corr1_lstm_test(1, 2);

mse2_lstm_train = mean((out_train2 - lstm_pred2_train').^2);
rmse2_lstm_train = sqrt(mean((out_train2 - lstm_pred2_train').^2));
mae2_lstm_train = mean(abs(out_train2 - lstm_pred2_train'));
mre2_lstm_train = mean(abs((out_train2 - lstm_pred2_train')./ out_train2));
corr2_lstm_train = corrcoef(out_train2, lstm_pred2_train');
r2_lstm_train = corr2_lstm_train(1, 2);

mse2_lstm_test = mean((out_test2 - lstm_pred2_test').^2);
rmse2_lstm_test = sqrt(mean((out_test2 - lstm_pred2_test').^2));
mae2_lstm_test = mean(abs(out_test2 - lstm_pred2_test'));
mre2_lstm_test = mean(abs((out_test2 - lstm_pred2_test')./ out_test2));
corr2_lstm_test = corrcoef(out_test2, lstm_pred2_test');
r2_lstm_test = corr2_lstm_test(1, 2);

mse3_lstm_train = mean((out_train3 - lstm_pred3_train').^2);
rmse3_lstm_train = sqrt(mean((out_train3 - lstm_pred3_train').^2));
mae3_lstm_train = mean(abs(out_train3 - lstm_pred3_train'));
mre3_lstm_train = mean(abs((out_train3 - lstm_pred3_train')./ out_train3));
corr3_lstm_train = corrcoef(out_train3, lstm_pred3_train');
r3_lstm_train = corr3_lstm_train(1, 2);

mse3_lstm_test = mean((out_test3 - lstm_pred3_test').^2);
rmse3_lstm_test = sqrt(mean((out_test3 - lstm_pred3_test').^2));
mae3_lstm_test = mean(abs(out_test3 - lstm_pred3_test'));
mre3_lstm_test = mean(abs((out_test3 - lstm_pred3_test')./ out_test3));
corr3_lstm_test = corrcoef(out_test3, lstm_pred3_test');
r3_lstm_test = corr3_lstm_test(1, 2);

%% 误差数据
% 训练集误差数据
train_errors = [
    mse1_lstm_train, rmse1_lstm_train, mae1_lstm_train, mre1_lstm_train, r1_lstm_train;
    mse2_lstm_train, rmse2_lstm_train, mae2_lstm_train, mre2_lstm_train, r2_lstm_train;
    mse3_lstm_train, rmse3_lstm_train, mae3_lstm_train, mre3_lstm_train, r3_lstm_train;
];

% 测试集误差数据
test_errors = [
    mse1_lstm_test, rmse1_lstm_test, mae1_lstm_test, mre1_lstm_test, r1_lstm_test;
    mse2_lstm_test, rmse2_lstm_test, mae2_lstm_test, mre2_lstm_test, r2_lstm_test;
    mse3_lstm_test, rmse3_lstm_test, mae3_lstm_test, mre3_lstm_test, r3_lstm_test;
];
