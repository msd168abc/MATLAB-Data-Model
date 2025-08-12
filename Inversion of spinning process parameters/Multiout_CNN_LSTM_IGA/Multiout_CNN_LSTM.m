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

%% CNN预测
% CNN数据准备
features_train = input_train(1:14, :); % 原棉质量指标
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
CNN_pred_train = predict(cnn_net,features_input_train_D);
cnn_pred1_train = mapminmax('reverse', CNN_pred_train(:,1), ps1);
cnn_pred2_train = mapminmax('reverse', CNN_pred_train(:,2), ps2);
cnn_pred3_train = mapminmax('reverse', CNN_pred_train(:,3), ps3);

CNN_pred_test = predict(cnn_net,features_input_test_D);
cnn_pred1_test = mapminmax('reverse', CNN_pred_test(:,1), ps1);
cnn_pred2_test = mapminmax('reverse', CNN_pred_test(:,2), ps2);
cnn_pred3_test = mapminmax('reverse', CNN_pred_test(:,3), ps3);

% 计算预测误差
mse1_cnn_train = mean((out_train1 - cnn_pred1_train).^2);
rmse1_cnn_train = sqrt(mean((out_train1 - cnn_pred1_train).^2));
mae1_cnn_train = mean(abs(out_train1 - cnn_pred1_train));
mre1_cnn_train = mean(abs((out_train1 - cnn_pred1_train)./ out_train1));
corr1_cnn_train = corrcoef(out_train1, cnn_pred1_train);
r1_cnn_train = corr1_cnn_train(1, 2);
s1_cnn_train = mse1_cnn_train + rmse1_cnn_train + mae1_cnn_train + ...
    mre1_cnn_train + 1/r1_cnn_train;

mse1_cnn_test = mean((out_test1 - cnn_pred1_test).^2);
rmse1_cnn_test = sqrt(mean((out_test1 - cnn_pred1_test).^2));
mae1_cnn_test = mean(abs(out_test1 - cnn_pred1_test));
mre1_cnn_test = mean(abs((out_test1 - cnn_pred1_test)./ out_test1));
corr1_cnn_test = corrcoef(out_test1, cnn_pred1_test);
r1_cnn_test = corr1_cnn_test(1, 2);
s1_cnn_test = mse1_cnn_test + rmse1_cnn_test + mae1_cnn_test + ...
    mre1_cnn_test + 1/r1_cnn_test;

mse2_cnn_train = mean((out_train2 - cnn_pred2_train).^2);
rmse2_cnn_train = sqrt(mean((out_train2 - cnn_pred2_train).^2));
mae2_cnn_train = mean(abs(out_train2 - cnn_pred2_train));
mre2_cnn_train = mean(abs((out_train2 - cnn_pred2_train)./ out_train2));
corr2_cnn_train = corrcoef(out_train2, cnn_pred2_train);
r2_cnn_train = corr2_cnn_train(1, 2);
s2_cnn_train = mse2_cnn_train + rmse2_cnn_train + mae2_cnn_train + ...
    mre2_cnn_train + 1/r2_cnn_train;

mse2_cnn_test = mean((out_test2 - cnn_pred2_test).^2);
rmse2_cnn_test = sqrt(mean((out_test2 - cnn_pred2_test).^2));
mae2_cnn_test = mean(abs(out_test2 - cnn_pred2_test));
mre2_cnn_test = mean(abs((out_test2 - cnn_pred2_test)./ out_test2));
corr2_cnn_test = corrcoef(out_test2, cnn_pred2_test);
r2_cnn_test = corr2_cnn_test(1, 2);
s2_cnn_test = mse2_cnn_test + rmse2_cnn_test + mae2_cnn_test + ...
    mre2_cnn_test + 1/r2_cnn_test;

mse3_cnn_train = mean((out_train3 - cnn_pred3_train).^2);
rmse3_cnn_train = sqrt(mean((out_train3 - cnn_pred3_train).^2));
mae3_cnn_train = mean(abs(out_train3 - cnn_pred3_train));
mre3_cnn_train = mean(abs((out_train3 - cnn_pred3_train)./ out_train3));
corr3_cnn_train = corrcoef(out_train3, cnn_pred3_train);
r3_cnn_train = corr3_cnn_train(1, 2);
s3_cnn_train = mse3_cnn_train + rmse3_cnn_train + mae3_cnn_train + ...
    mre3_cnn_train + 1/r3_cnn_train;

mse3_cnn_test = mean((out_test3 - cnn_pred3_test).^2);
rmse3_cnn_test = sqrt(mean((out_test3 - cnn_pred3_test).^2));
mae3_cnn_test = mean(abs(out_test3 - cnn_pred3_test));
mre3_cnn_test = mean(abs((out_test3 - cnn_pred3_test)./ out_test3));
corr3_cnn_test = corrcoef(out_test3, cnn_pred3_test);
r3_cnn_test = corr3_cnn_test(1, 2);
s3_cnn_test = mse3_cnn_test + rmse3_cnn_test + mae3_cnn_test + ...
    mre3_cnn_test + 1/r3_cnn_test;

% 提取CNN特征
featureLayer = numel(cnn_net.Layers)-2;
disp(['提取的CNN特征层: ', num2str(featureLayer)])
best_features_train = activations(cnn_net, features_input_train_D, featureLayer, 'OutputAs', 'rows');
best_features_test = activations(cnn_net, features_input_test_D, featureLayer, 'OutputAs', 'rows');
best_features_train = double(best_features_train)';
best_features_test = double(best_features_test)';

%% LSTM预测
% 数据准备
combined_input_train = cat(1, best_features_train, process_params_train);
combined_input_test = cat(1, best_features_test, process_params_test);
num_features = numel(combined_input_train(:,1)); % 输入特征维度
num_labels = size(output_train, 1); % 输出标签维度

% 搭建LSTM网络
lstm_layers = [
    sequenceInputLayer(num_features,'Name','input')
    lstmLayer(128, 'Name','lstm','OutputMode', 'sequence')
    dropoutLayer(0.2,'Name','drop')
    reluLayer('name','relu')
    fullyConnectedLayer(num_labels,'Name','fc')
    regressionLayer('Name','regressionoutput')
];

disp('LSTM网络层信息:')
disp(lstm_layers)
analyzeNetwork(lstm_layers)

% 训练LSTM网络
lstm_net = trainNetwork(combined_input_train, output_train, lstm_layers,...
    trainingOptions('adam','MaxEpochs', 200,...
    'InitialLearnRate', 0.005,'LearnRateSchedule','piecewise',...
    'LearnRateDropFactor' , 0.5,'LearnRateDropPeriod', 100,...
    'L2Regularization', 0.001, 'GradientThreshold', 1,...
    'Plots','training-progress','Verbose',false));

% 时间展开步长度
numTimeStepsTrain = numel(combined_input_train(1,:));
numTimeStepsTest = numel(combined_input_test(1,:));

% 单步递归预测
LSTM_Pred_train = [];
for i = 1:numTimeStepsTrain
    [lstm_net, LSTM_Pred_train(:,i)] = predictAndUpdateState(lstm_net, combined_input_train(:,i),...
        'ExecutionEnvironment','cpu');
end

LSTM_Pred_test = [];
for i = 1:numTimeStepsTest
    [lstm_net, LSTM_Pred_test(:,i)] = predictAndUpdateState(lstm_net, combined_input_test(:,i),...
        'ExecutionEnvironment','cpu');
end

% 预测值反归一化
cnn_lstm_pred1_train = mapminmax('reverse', LSTM_Pred_train(1,:), ps1);
cnn_lstm_pred2_train = mapminmax('reverse', LSTM_Pred_train(2,:), ps2);
cnn_lstm_pred3_train = mapminmax('reverse', LSTM_Pred_train(3,:), ps3);

cnn_lstm_pred1_test = mapminmax('reverse', LSTM_Pred_test(1,:), ps1);
cnn_lstm_pred2_test = mapminmax('reverse', LSTM_Pred_test(2,:), ps2);
cnn_lstm_pred3_test = mapminmax('reverse', LSTM_Pred_test(3,:), ps3);

% 计算预测误差
mse1_cnn_lstm_train = mean((out_train1 - cnn_lstm_pred1_train').^2);
rmse1_cnn_lstm_train = sqrt(mean((out_train1 - cnn_lstm_pred1_train').^2));
mae1_cnn_lstm_train = mean(abs(out_train1 - cnn_lstm_pred1_train'));
mre1_cnn_lstm_train = mean(abs((out_train1 - cnn_lstm_pred1_train')./ out_train1));
corr1_cnn_lstm_train = corrcoef(out_train1, cnn_lstm_pred1_train');
r1_cnn_lstm_train = corr1_cnn_lstm_train(1, 2);
s1_cnn_lstm_train = mse1_cnn_lstm_train + rmse1_cnn_lstm_train + mae1_cnn_lstm_train + ...
    mre1_cnn_lstm_train + 1/r1_cnn_lstm_train;

mse1_cnn_lstm_test = mean((out_test1 - cnn_lstm_pred1_test').^2);
rmse1_cnn_lstm_test = sqrt(mean((out_test1 - cnn_lstm_pred1_test').^2));
mae1_cnn_lstm_test = mean(abs(out_test1 - cnn_lstm_pred1_test'));
mre1_cnn_lstm_test = mean(abs((out_test1 - cnn_lstm_pred1_test')./ out_test1));
corr1_cnn_lstm_test = corrcoef(out_test1, cnn_lstm_pred1_test');
r1_cnn_lstm_test = corr1_cnn_lstm_test(1, 2);
s1_cnn_lstm_test = mse1_cnn_lstm_test + rmse1_cnn_lstm_test + mae1_cnn_lstm_test + ...
    mre1_cnn_lstm_test + 1/r1_cnn_lstm_test;
s1_cnn_lstm_TEST = rmse1_cnn_lstm_test + mae1_cnn_lstm_test + ...
    mre1_cnn_lstm_test + 1/r1_cnn_lstm_test;

mse2_cnn_lstm_train = mean((out_train2 - cnn_lstm_pred2_train').^2);
rmse2_cnn_lstm_train = sqrt(mean((out_train2 - cnn_lstm_pred2_train').^2));
mae2_cnn_lstm_train = mean(abs(out_train2 - cnn_lstm_pred2_train'));
mre2_cnn_lstm_train = mean(abs((out_train2 - cnn_lstm_pred2_train')./ out_train2));
corr2_cnn_lstm_train = corrcoef(out_train2, cnn_lstm_pred2_train');
r2_cnn_lstm_train = corr2_cnn_lstm_train(1, 2);
s2_cnn_lstm_train = mse2_cnn_lstm_train + rmse2_cnn_lstm_train + mae2_cnn_lstm_train + ...
    mre2_cnn_lstm_train + 1/r2_cnn_lstm_train;

mse2_cnn_lstm_test = mean((out_test2 - cnn_lstm_pred2_test').^2);
rmse2_cnn_lstm_test = sqrt(mean((out_test2 - cnn_lstm_pred2_test').^2));
mae2_cnn_lstm_test = mean(abs(out_test2 - cnn_lstm_pred2_test'));
mre2_cnn_lstm_test = mean(abs((out_test2 - cnn_lstm_pred2_test')./ out_test2));
corr2_cnn_lstm_test = corrcoef(out_test2, cnn_lstm_pred2_test');
r2_cnn_lstm_test = corr2_cnn_lstm_test(1, 2);
s2_cnn_lstm_test = mse2_cnn_lstm_test + rmse2_cnn_lstm_test + mae2_cnn_lstm_test + ...
    mre2_cnn_lstm_test + 1/r2_cnn_lstm_test;
s2_cnn_lstm_TEST = rmse2_cnn_lstm_test + mae2_cnn_lstm_test + ...
    mre2_cnn_lstm_test + 1/r2_cnn_lstm_test;

mse3_cnn_lstm_train = mean((out_train3 - cnn_lstm_pred3_train').^2);
rmse3_cnn_lstm_train = sqrt(mean((out_train3 - cnn_lstm_pred3_train').^2));
mae3_cnn_lstm_train = mean(abs(out_train3 - cnn_lstm_pred3_train'));
mre3_cnn_lstm_train = mean(abs((out_train3 - cnn_lstm_pred3_train')./ out_train3));
corr3_cnn_lstm_train = corrcoef(out_train3, cnn_lstm_pred3_train');
r3_cnn_lstm_train = corr3_cnn_lstm_train(1, 2);
s3_cnn_lstm_train = mse3_cnn_lstm_train + rmse3_cnn_lstm_train + mae3_cnn_lstm_train + ...
    mre3_cnn_lstm_train + 1/r3_cnn_lstm_train;

mse3_cnn_lstm_test = mean((out_test3 - cnn_lstm_pred3_test').^2);
rmse3_cnn_lstm_test = sqrt(mean((out_test3 - cnn_lstm_pred3_test').^2));
mae3_cnn_lstm_test = mean(abs(out_test3 - cnn_lstm_pred3_test'));
mre3_cnn_lstm_test = mean(abs((out_test3 - cnn_lstm_pred3_test')./ out_test3));
corr3_cnn_lstm_test = corrcoef(out_test3, cnn_lstm_pred3_test');
r3_cnn_lstm_test = corr3_cnn_lstm_test(1, 2);
s3_cnn_lstm_test = mse3_cnn_lstm_test + rmse3_cnn_lstm_test + mae3_cnn_lstm_test + ...
    mre3_cnn_lstm_test + 1/r3_cnn_lstm_test;
s3_cnn_lstm_TEST = rmse3_cnn_lstm_test + mae3_cnn_lstm_test + ...
    mre3_cnn_lstm_test + 1/r3_cnn_lstm_test;

% 导入LSTM网络预测数据
mse1_lstm_train = 0.373441091182170; 
rmse1_lstm_train = 0.611098266387796;
mae1_lstm_train = 0.426951283293928; 
mre1_lstm_train = 0.0323598792943092; 
r1_lstm_train = 0.865658875348198;
s1_lstm_train = mse1_lstm_train + rmse1_lstm_train + mae1_lstm_train + ...
    mre1_lstm_train + 1/r1_lstm_train;

mse1_lstm_test = 0.419703700823944; 
rmse1_lstm_test = 0.647845429731463;
mae1_lstm_test = 0.454040776531190; 
mre1_lstm_test = 0.0339328392181322;
r1_lstm_test = 0.852380881684865;
s1_lstm_test = mse1_lstm_test + rmse1_lstm_test + mae1_lstm_test + ...
    mre1_lstm_test + 1/r1_lstm_test;
s1_lstm_TEST = rmse1_lstm_test + mae1_lstm_test + ...
    mre1_lstm_test + 1/r1_lstm_test;

mse2_lstm_train = 0.395907309998738; 
rmse2_lstm_train = 0.629211657551525;
mae2_lstm_train = 0.481039143715833; 
mre2_lstm_train = 0.0523451597616832; 
r2_lstm_train = 0.805410285116839;
s2_lstm_train = mse2_lstm_train + mse2_lstm_train + rmse2_lstm_train + mae2_lstm_train + ...
    mre2_lstm_train + 1/r2_lstm_train;

mse2_lstm_test = 0.398595948508436; 
rmse2_lstm_test = 0.631344556093133;
mae2_lstm_test = 0.492420320961365; 
mre2_lstm_test = 0.0533225630876457;
r2_lstm_test = 0.786032614812105;
s2_lstm_test = mse2_lstm_test + rmse2_lstm_test + mae2_lstm_test + ...
    mre2_lstm_test + 1/r2_lstm_test;
s2_lstm_TEST = rmse2_lstm_test + mae2_lstm_test + ...
    mre2_lstm_test + 1/r2_lstm_test;

mse3_lstm_train = 0.471748865636314; 
rmse3_lstm_train = 0.686839767075490;
mae3_lstm_train = 0.553961854871189; 
mre3_lstm_train = 0.0330907873503457; 
r3_lstm_train = 0.917801700409155;
s3_lstm_train = mse3_lstm_train + rmse3_lstm_train + mae3_lstm_train + ...
    mre3_lstm_train + 1/r3_lstm_train;

mse3_lstm_test = 0.596430725130188; 
rmse3_lstm_test = 0.772289275550417;
mae3_lstm_test = 0.634116440692613; 
mre3_lstm_test = 0.0382612368408032;
r3_lstm_test = 0.895168763241021;
s3_lstm_test = mse3_lstm_test + rmse3_lstm_test + mae3_lstm_test + ...
    mre3_lstm_test + 1/r3_lstm_test;
s3_lstm_TEST = rmse3_lstm_test + mae3_lstm_test + ...
    mre3_lstm_test + 1/r3_lstm_test;

% 导出CNN/LSTM网络
save('cnn_net.mat', 'cnn_net');
save('lstm_net.mat', 'lstm_net');

% 加载LSTM网络预测数据
load('lstm_pred1_train.mat');
load('lstm_pred2_train.mat');
load('lstm_pred3_train.mat');
load('lstm_pred1_test.mat');
load('lstm_pred2_test.mat');
load('lstm_pred3_test.mat');

%% 结果可视化
% 条干CV预测结果对比
figure;
subplot(2,1,1)
plot(1:length(out_train1), out_train1,'-.');
hold on;
plot(1:length(out_train1), cnn_pred1_train,'-');
plot(1:length(out_train1), lstm_pred1_train,'-');
plot(1:length(out_train1), cnn_lstm_pred1_train,'-');
grid on;
legend('Actual Values','CNN','LSTM','CNN-LSTM');
xlabel('Sample Numbers');
ylabel('Yarn CV');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
subplot(2,1,2)
plot(1:length(out_test1), out_test1,'-.');
hold on;
plot(1:length(out_test1), cnn_pred1_test,'-');
plot(1:length(out_test1), lstm_pred1_test,'-');
plot(1:length(out_test1), cnn_lstm_pred1_test,'-');
grid on;
legend('Actual Values','CNN','LSTM','CNN-LSTM');
xlabel('Sample Numbers');
ylabel('Yarn CV');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

% 单强CV预测结果对比
figure;
subplot(2,1,1)
plot(1:length(out_train2), out_train2,'-.');
hold on;
plot(1:length(out_train2), cnn_pred2_train,'-');
plot(1:length(out_train2), lstm_pred2_train,'-');
plot(1:length(out_train2), cnn_lstm_pred2_train,'-');
grid on;
legend('Actual Values','CNN','LSTM','CNN-LSTM');
xlabel('Sample Numbers');
ylabel('Yarn Strength CV');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
subplot(2,1,2)
plot(1:length(out_test2), out_test2,'-.');
hold on;
plot(1:length(out_test2), cnn_pred2_test,'-');
plot(1:length(out_test2), lstm_pred2_test,'-');
plot(1:length(out_test2), cnn_lstm_pred2_test,'-');
grid on;
legend('Actual Values','CNN','LSTM','CNN-LSTM');
xlabel('Sample Numbers');
ylabel('Yarn Strength CV');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

% 断裂强度预测结果对比
figure;
subplot(2,1,1)
plot(1:length(out_train3), out_train3,'-.');
hold on;
plot(1:length(out_train3), cnn_pred3_train,'-');
plot(1:length(out_train3), lstm_pred3_train,'-');
plot(1:length(out_train3), cnn_lstm_pred3_train,'-');
grid on;
legend('Actual Values','CNN','LSTM','CNN-LSTM');
xlabel('Sample Numbers');
ylabel('Yarn Breaking Strength');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
subplot(2,1,2)
plot(1:length(out_test3), out_test3,'-.');
hold on;
plot(1:length(out_test3), cnn_pred3_test,'-');
plot(1:length(out_test3), lstm_pred3_test,'-');
plot(1:length(out_test3), cnn_lstm_pred3_test,'-');
grid on;
legend('Actual Values','CNN','LSTM','CNN-LSTM');
xlabel('Sample Numbers');
ylabel('Yarn Breaking Strength');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 预测精度对比
figure;
AA = [s1_cnn_train, s1_cnn_test, s1_lstm_train, s1_lstm_test, s1_cnn_lstm_train, s1_cnn_lstm_test ;...
      s2_cnn_train, s2_cnn_test, s2_lstm_train, s2_lstm_test, s2_cnn_lstm_train, s2_cnn_lstm_test  ;...
      s3_cnn_train, s3_cnn_test, s3_lstm_train, s3_lstm_test, s3_cnn_lstm_train, s3_cnn_lstm_test];
B = bar(AA);
xticklabels({'Yarn CV', 'Yarn Strength CV', 'Yarn Breaking Strength'});
ylabel('S Values');
% 设置图例，横向放置，调整字体大小
legend('CNN Train', 'CNN Test', 'LSTM Train', 'LSTM Test', 'CNN-LSTM Train', 'CNN-LSTM Test', ...
     'FontSize', 7);
% 设置条形图的颜色
B(1).FaceColor = [112, 158, 217] / 255; % 柔和蓝色
B(2).FaceColor = [173, 216, 230] / 255; % 柔和淡蓝
B(3).FaceColor = [255, 186, 122] / 255; % 柔和橙色
B(4).FaceColor = [255, 220, 186] / 255; % 柔和淡橙
B(5).FaceColor = [192, 133, 215] / 255; % 柔和紫色
B(6).FaceColor = [220, 198, 230] / 255; % 柔和淡紫
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 预测精度对比
a1 = [s1_cnn_train s2_cnn_train s3_cnn_train];
a2 = [s1_cnn_test s2_cnn_test s3_cnn_test];
a3 = [s1_lstm_train s2_lstm_train s3_lstm_train];
a4 = [s1_lstm_test s2_lstm_test s3_lstm_test];
a5 = [s1_cnn_lstm_train s2_cnn_lstm_train s3_cnn_lstm_train];
a6 = [s1_cnn_lstm_test s2_cnn_lstm_test s3_cnn_lstm_test];

% 定义颜色组
deep_colors = {'#0072BD', '#D95319', '#EDB120'}; % 普蓝、暗橘、中黄

figure;
plot(a1, 'o-.', 'LineWidth', 1.2, 'Color', deep_colors{1});
hold on;
plot(a2, 'o-', 'LineWidth', 1.2, 'Color', deep_colors{1});
plot(a3, 's-.', 'LineWidth', 1.2, 'Color', deep_colors{2});
plot(a4, 's-', 'LineWidth', 1.2, 'Color', deep_colors{2});
plot(a5, 'h-.', 'LineWidth', 1.2, 'Color', deep_colors{3});
plot(a6, 'h-', 'LineWidth', 1.2, 'Color', deep_colors{3});
% 设置y轴范围
ylim([1.5 3.5])
xticks(1:3);
labels = {'Yarn CV', 'Yarn Strength CV', 'Yarn Breaking Strength'};
xticklabels(labels);
legend('CNN Train', 'CNN Test', 'LSTM Train', 'LSTM Test', 'CNN-LSTM Train', 'CNN-LSTM Test', ...
    'FontSize', 10, 'Location', 'best');
ylabel('S Values');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 测试集预测精度对比
a7 = [s1_lstm_TEST s2_lstm_TEST s3_lstm_TEST];
a8 = [s1_cnn_lstm_TEST s2_cnn_lstm_TEST s3_cnn_lstm_TEST];

figure;
plot(a7, 'o-', 'LineWidth', 1.2);
hold on;
plot(a8, 's-', 'LineWidth', 1.2);
% 设置y轴范围
ylim([1.6 2.7])
xticks(1:3);
labels = {'条干CV', '单强CV', '断裂强度'};
xticklabels(labels);
legend('LSTM', 'CNN-LSTM', ...
    'FontSize', 10, 'Location', 'best');
ylabel('S值');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
