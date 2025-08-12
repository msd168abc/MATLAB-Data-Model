%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(129);

% 导入数据
orig_data = xlsread('条干CV3.xlsx');
orig_data = [orig_data(:,1:end-6),orig_data(:,end)]; % 剔除工艺参数

% 标准化
[data, ~] = mapminmax(orig_data', 0,1);
data = data';

% 绝对值矩阵最大值/最小值
abs_data = abs(data(:, 1:end-1)-data(:, end));
d_max = max(max(abs_data));
d_min = min(min(abs_data));

a = 0.5; % 分辨系数 

% 计算原棉指标关联系数/关联度
laimte = (d_min + a * d_max)./(abs_data + a * d_max);
grey_gamma = mean(laimte);

% 筛选原棉指标序列号
grey_gamma_threshold = 0.5;
[~, idx] = sort(grey_gamma,'descend'); 
selected_idx = idx(grey_gamma(idx) > grey_gamma_threshold);

% 从orig_data中提取筛选后的列
data1 = orig_data(:, end); 
data1 = [orig_data(:, selected_idx), data1];

% 划分训练集/测试集
features = data1(:, 1:end-1);   
labels = data1(:, end); % 最后一列为标签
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

%% LSTM预测

num_features = numel(input_train(:,1)); % 输入特征维度
num_labels = size(output_train, 1); % 输出标签维度

% 搭建LSTM网络
lstm_layers = [
    sequenceInputLayer(num_features,"Name","input")
    lstmLayer(200, "Name","lstm",'OutputMode', 'sequence')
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
    trainingOptions('adam','MaxEpochs', 500,...
    'InitialLearnRate', 0.005,'LearnRateSchedule','piecewise',...
    'LearnRateDropFactor' , 0.5,'LearnRateDropPeriod', 100,...
    'L2Regularization', 0.001, 'GradientThreshold', 1,...
    'Plots','training-progress','Verbose',false));

% 初始化预测
first_train = input_train(:, floor(num_train * 0.9): num_train);
lstm_net = predictAndUpdateState(lstm_net, first_train);
numTimeStepsTest = numel(input_test(1,:)); % 测试集时间展开步长度

% 多变量/单输出/单步递归预测
Pred_test = [];
for i = 1:numTimeStepsTest
    [lstm_net, Pred_test(:,i)] = predictAndUpdateState(lstm_net, input_test(:,i),'ExecutionEnvironment','cpu');
end

% 预测值反归一化
LSTM_pred = mapminmax('reverse', Pred_test, ps2);

% 打印预测误差
rmse = sqrt(mean((LSTM_pred' - out_test).^2));
disp(['LSTM根均方误差 (RMSE): ', num2str(rmse)]);
mae = mean(abs(LSTM_pred' - out_test));
disp(['LSTM平均绝对误差 (MAE): ', num2str(mae)])
mre = mean(abs((LSTM_pred' - out_test)./out_test));
disp(['LSTM平均相对误差 (MRE): ', num2str(mre*100),'%'])
error = abs((LSTM_pred' - out_test)./out_test);
corr_coefficient = corrcoef(out_test, LSTM_pred');
r = corr_coefficient(1, 2);
disp(['LSTM相关系数 (r): ', num2str(r)]);

%% 结果可视化
figure;
combined_actual = [out_train; out_test]; % 将实际值连起来
plot(combined_actual, '-', 'LineWidth', 1.2);
hold on;
plot(length(out_train) + 1:length(combined_actual), LSTM_pred, 'k-', 'LineWidth', 1.2);
grid on;
legend('测试集实际值', 'LSTM预测值');
xlabel('样本编号');
ylabel('条干CV');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

figure;
subplot(2, 1, 1);
start_idx = length(out_train)+1;  % 设置放大的起始索引
end_idx = length(combined_actual);   % 设置放大的结束索引
plot(start_idx:end_idx, out_test, '-', 'LineWidth', 0.8);
hold on;
plot(start_idx:end_idx, LSTM_pred, 'm-^', 'LineWidth', 0.8);
grid on;
legend('测试集实际值', 'LSTM预测值');
xlabel('样本编号');
ylabel('条干CV');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

subplot(2,1,2);
stem(out_test - LSTM_pred', 'm-^', 'LineWidth', 0.8);
legend('LSTM预测误差');
xlabel('样本编号');
ylabel('Error');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
