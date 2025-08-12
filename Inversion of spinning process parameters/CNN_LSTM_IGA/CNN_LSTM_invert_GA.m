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

%% CNN预测
% CNN数据准备
features_train = input_train(1:14, :); % 原棉质量指标
features_test = input_test(1:14, :);

process_params_train = input_train(15:19, :); % 提取各工序工艺参数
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
CNN_pred = predict(cnn_net,features_input_test_D);
cnn_pred = mapminmax('reverse', CNN_pred, ps2);

% 打印预测误差
rmse_cnn = sqrt(mean((out_test - cnn_pred).^2));
disp(['CNN根均方误差(RMSE)：', num2str(rmse_cnn)]);
mae_cnn = mean(abs(out_test - cnn_pred));
disp(['CNN平均绝对误差（MAE）：',num2str(mae_cnn)])
mre_cnn = mean(abs((out_test - cnn_pred)./out_test));
disp(['CNN平均相对误差（MRE）：',num2str(mre_cnn*100),'%'])
CNN_error = abs((cnn_pred - out_test)./out_test);
CNN_corr_coefficient = corrcoef(out_test, cnn_pred);
CNN_r = CNN_corr_coefficient(1, 2);
disp(['CNN相关系数（r）：', num2str(CNN_r)]);

%% LSTM预测
% 提取CNN特征
featureLayer = numel(cnn_net.Layers)-2;
disp(['提取的CNN特征层: ', num2str(featureLayer)])
best_features_train = activations(cnn_net, features_input_train_D, featureLayer, 'OutputAs', 'rows');
best_features_test = activations(cnn_net, features_input_test_D, featureLayer, 'OutputAs', 'rows');
best_features_train = double(best_features_train)';
best_features_test = double(best_features_test)';

% 数据准备
combined_input_train = cat(1, best_features_train, process_params_train);
combined_input_test = cat(1, best_features_test, process_params_test);
num_features = numel(combined_input_train(:,1)); % 输入特征维度
num_labels = size(output_train, 1); % 输出标签维度

% 搭建LSTM网络
lstm_layers = [
    sequenceInputLayer(num_features,'Name','input')
    lstmLayer(200, 'Name','lstm','OutputMode', 'sequence')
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
    trainingOptions('adam','MaxEpochs', 160,...
    'InitialLearnRate', 0.005,'LearnRateSchedule','piecewise',...
    'LearnRateDropFactor' , 0.5,'LearnRateDropPeriod', 80,...
    'L2Regularization', 0.001, 'GradientThreshold', 1,...
    'Plots','training-progress','Verbose',false));

% 初始化预测
first_train = combined_input_train(:, floor(num_train * 0.9): num_train);
lstm_net = predictAndUpdateState(lstm_net, first_train);
numTimeStepsTest = numel(combined_input_test(1,:)); % 测试集时间展开步长度

% 多变量/单输出/单步递归预测
Pred_test = [];
for i = 1:numTimeStepsTest
    [lstm_net, Pred_test(:,i)] = predictAndUpdateState(lstm_net, combined_input_test(:,i),...
        'ExecutionEnvironment','cpu');
end

% 预测值反归一化
LSTM_test_pred = mapminmax('reverse', Pred_test, ps2);

% 打印预测误差
LSTM_rmse = sqrt(mean((LSTM_test_pred' - out_test).^2));
disp(['CNN-LSTM均方根误差 (RMSE): ', num2str(LSTM_rmse)]);
LSTM_mae = mean(abs(LSTM_test_pred' - out_test));
disp(['CNN-LSTM平均绝对误差 (MAE): ', num2str(LSTM_mae)])
LSTM_mape = mean(abs((LSTM_test_pred' - out_test)./out_test));
disp(['CNN-LSTM平均相对误差 (MRE): ', num2str(LSTM_mape*100),'%'])
LSTM_error = abs((LSTM_test_pred' - out_test)./out_test);
LSTM_corr_coefficient = corrcoef(out_test, LSTM_test_pred');
LSTM_r = LSTM_corr_coefficient(1, 2);
disp(['CNN-LSTM相关系数 (r): ', num2str(LSTM_r)]);

%% GA参数初始化
iter_num = 100; % 迭代次数
group_num = 40; % 种群规模
cross_rate = 0.5;
mutation_rate = 0.4;

% 原棉质量指标范围
min_in_test = min(features_test');
max_in_test = max(features_test');

num_all = size(features_test, 2); % 辨识参数个数

% 染色体长度
lenchrom = ones(1, num_all);

% 第1个原棉质量指标参数范围
limit = [min_in_test(:,1) * ones(num_all, 1) max_in_test(:,1) * ones(num_all, 1)];

% 初始化种群
for i = 1:group_num
    initial = rand(1, length(lenchrom));  % 产生0-1的随机数
    initial_chrom(i,:) = limit(:,1)' + (limit(:,2) - limit(:,1))'.* initial; % 变成一行染色体的形式
    
    % 染色体替换原棉质量指标参数
    features_test_chrom = features_test;
    num_replace_feature1 = 8; % 第1个原棉质量指标序列号
    features_test_chrom(num_replace_feature1, :) = initial_chrom(i, :);

    % 替换后 - 提取CNN特征/LSTM数据准备
    features_input_test_chrom_D = double(reshape(features_test_chrom, size(features_test_chrom, 1),...
        1, 1, size(features_test_chrom, 2)));
    best_features_test_chrom = activations(cnn_net, features_input_test_chrom_D, featureLayer,...
        'OutputAs', 'rows');
    best_features_test_chrom = double(best_features_test_chrom)';
    combined_input_test_chrom = cat(1, best_features_test_chrom, process_params_test);

    % 替换后 - LSTM多变量/单输出/单步递归预测
    lstm_net = predictAndUpdateState(lstm_net, first_train); % 初始化预测
    numTimeStepsTest = numel(combined_input_test_chrom(1,:)); % 时间展开步长度
    Pred_test_chrom = [];

    for j = 1:numTimeStepsTest
        [lstm_net, Pred_test_chrom(:,j)] = predictAndUpdateState(lstm_net, combined_input_test_chrom(:,j),...
            'ExecutionEnvironment','cpu');
    end

    % 初始适应度 - 根均方误差（倒数）
    prediction_error = sqrt(mean((Pred_test_chrom(end, :) - output_test).^2));
    fitness(i) = 1 / prediction_error;
end

% 初始全局和局部最优解
[global_fitness, bestindex] = min(fitness); % 全局最优适应度
best_chrom = initial_chrom(bestindex, :);  % 最好的染色体

local_fitness = fitness; % 个体最优适应度
local_chrom = initial_chrom; % 个体最优解

% 每一代种群的平均适应度
avgfitness_gen = zeros(1, iter_num);

%% 迭代寻优
input_chrom = initial_chrom;
for i = 1:iter_num
    % 选择
    [new_chrom, new_fitness] = Select(input_chrom, fitness, group_num);
    
    % 交叉
    new_chrom = Cross(cross_rate, lenchrom, new_chrom, group_num, limit);
    
    % 变异
    new_chrom = Mutation(mutation_rate, lenchrom, new_chrom, group_num, i, iter_num, limit);
    
    % 更新适应度
    for j = 1:group_num
        
        % 个体位置限制
        new_chrom(j,:) = max(min(new_chrom(j,:), limit(1,2)), limit(1,1));
        
        % 染色体替换原棉质量指标参数
        features_test_chrom = features_test;
        num_replace_feature1 = 8; % 第1个原棉质量指标序列号
        features_test_chrom(num_replace_feature1, :) = new_chrom(j,:);

        % 替换后 - 提取CNN特征/LSTM数据准备
        features_input_test_chrom_D = double(reshape(features_test_chrom, size(features_test_chrom, 1),...
            1, 1, size(features_test_chrom, 2)));
        best_features_test_chrom = activations(cnn_net, features_input_test_chrom_D, featureLayer,...
            'OutputAs', 'rows');
        best_features_test_chrom = double(best_features_test_chrom)';
        combined_input_test_chrom = cat(1, best_features_test_chrom, process_params_test);

        % 替换后 - LSTM多变量/单输出/单步递归预测
        lstm_net = predictAndUpdateState(lstm_net, first_train); % 初始化预测
        numTimeStepsTest = numel(combined_input_test_chrom(1,:)); % 时间展开步长度
        Pred_test_chrom = [];

        for k = 1:numTimeStepsTest
            [lstm_net, Pred_test_chrom(:,k)] = predictAndUpdateState(lstm_net,...
                combined_input_test_chrom(:,k),'ExecutionEnvironment','cpu');
        end

        % 更新适应度
        prediction_error = sqrt(mean((Pred_test_chrom(end, :) - output_test).^2));
        new_fitness(j) = 1 / prediction_error;
        
        % 个体最优更新
        if local_fitness(j) < new_fitness(j)
            local_fitness(j) = new_fitness(j);
            local_chrom(j,:) = new_chrom(j,:);
        end
        
        % 群体最优更新
        if global_fitness < new_fitness(j)
            global_fitness = new_fitness(j);
            best_chrom = new_chrom(j,:);
        end

    end
    
    % 记录每一代的全局最优适应度和平均适应度
    bestfitness_gen(i) = global_fitness;
    avgfitness_gen(i) = sum(new_fitness) / group_num;

end
    
% 返回最优参数
best_params_GA = best_chrom;
disp('最优反演参数为：')
BestCottonBlendingRatio = best_params_GA

%% 反演再预测
% GA反演参数替换对应原棉质量指标
features_test_invert_GA = input_test(1:14, :);
features_test_invert_GA(num_replace_feature1, :) = best_chrom; % 替换第1个指标

% GA反演后 - 提取CNN特征/LSTM数据准备
features_input_test_D_invert_GA  = double(reshape(features_test_invert_GA, size(features_test_invert_GA, 1),...
    1, 1, size(features_test_invert_GA, 2)));
best_features_test_invert_GA = activations(cnn_net, features_input_test_D_invert_GA, featureLayer,...
    'OutputAs', 'rows');
best_features_test_invert_GA = double(best_features_test_invert_GA)';
combined_input_test_invert_GA = cat(1, best_features_test_invert_GA, process_params_test);

% GA反演后 - LSTM多变量/单输出/单步递归预测
lstm_net = predictAndUpdateState(lstm_net, first_train); % 初始化预测
numTimeStepsTest = numel(combined_input_test_invert_GA(1,:)); % 时间展开步长度
Pred_test_invert_GA = [];
for j = 1:numTimeStepsTest
    [lstm_net, Pred_test_invert_GA(:,j)] = predictAndUpdateState(lstm_net, combined_input_test_invert_GA(:,j),...
        'ExecutionEnvironment','cpu');
end

% GA反演后 - 预测值反归一化
LSTM_test_pred_invert_GA = mapminmax('reverse', Pred_test_invert_GA, ps2);

% GA预测误差
LSTM_rmse_invert_GA = sqrt(mean((LSTM_test_pred_invert_GA' - out_test).^2));
disp(['GA反演均方根误差 (RMSE): ', num2str(LSTM_rmse_invert_GA)]);
LSTM_mae_inert_GA = mean(abs(LSTM_test_pred_invert_GA' - out_test));
disp(['GA反演平均绝对误差 (MAE): ', num2str(LSTM_mae_inert_GA)])
LSTM_mre_invert_GA = mean(abs((LSTM_test_pred_invert_GA' - out_test)./out_test));
disp(['GA反演平均相对误差 (MRE): ', num2str(LSTM_mre_invert_GA * 100),'%'])
LSTM_corr_coefficient_invert_GA = corrcoef(out_test, LSTM_test_pred_invert_GA);
LSTM_linear_correlation_invert_GA = LSTM_corr_coefficient_invert_GA(1, 2);
disp(['GA反演线性相关系数 (r): ', num2str(LSTM_linear_correlation_invert_GA)]);

%% 反演参数结果可视化
% 计算反演参数误差
chrom_denormalized_1 = mapminmax('reverse', best_chrom, ps1);
chrom_denorm_1 = chrom_denormalized_1(num_replace_feature1,:)';
chrom_error1 = abs(chrom_denorm_1 - in_test(:, num_replace_feature1));
[~,idx1] = max(chrom_error1);
chrom_max_error1 = chrom_error1(idx1);
         
% 绘制反演参数误差棒图（1/2绝对误差）
figure;
errorbar(1:num_all, chrom_denorm_1, chrom_error1/2, '-', 'LineWidth', 1.2);
hold on;
% 标注最大误差棒
plot(idx1, chrom_denormalized_1(num_replace_feature1, idx1) + chrom_max_error1/2, 'k*', 'LineWidth', 1.2);
xlabel('样本编号');
ylabel('反演参数');
legend('纤维平均长度');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
set(gca,'XTick',1:1:length(chrom_denorm_1));
grid off; % 去掉背景网格线
axis normal;

% 适应度曲线
figure;
plot(1:length(avgfitness_gen), avgfitness_gen,'-o','LineWidth',1.2);
hold on;
plot(1:length(bestfitness_gen), bestfitness_gen,'-k','LineWidth',1.2);
legend('平均适应度','最佳适应度');
xlabel('迭代次数');
ylabel('适应度值');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 正反演预测结果可视化
% 绘制预测值图像
figure;
subplot(2,1,1);
combined_actual = [out_train; out_test]; % 将实际值连起来
start_idx = length(out_train) + 1; % 设置放大的起始索引
end_idx = length(combined_actual); % 设置放大的结束索引
plot(start_idx:end_idx, out_test, '-', 'LineWidth', 0.8);
hold on;
plot(start_idx:end_idx, LSTM_test_pred, 'm-^', 'LineWidth', 0.8);
plot(start_idx:end_idx, LSTM_test_pred_invert_GA, 'k-*', 'LineWidth', 0.8);
legend('实际值','CNN-LSTM正演预测值', 'GA反演后正演预测值');
xlabel('样本编号');
ylabel('条干CV');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

% 绘制预测误差图
subplot(2,1,2);
stem(out_test - LSTM_test_pred', 'm-^', 'LineWidth', 0.8);
hold on;
stem(out_test - LSTM_test_pred_invert_GA', 'k-*', 'LineWidth', 0.8);
legend('CNN-LSTM正演预测误差','GA反演后正演预测误差');
xlabel('样本编号');
ylabel('Error');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
