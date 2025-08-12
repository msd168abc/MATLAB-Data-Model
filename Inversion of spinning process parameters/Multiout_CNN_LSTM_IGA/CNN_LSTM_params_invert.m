%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(129);
%rng(16),单强CV3,LSTM隐层单元数256
%rng(18),断裂强度3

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
CNN_pred = predict(cnn_net,features_input_test_D);
cnn_pred_test = mapminmax('reverse', CNN_pred, ps2);

% 计算预测误差
rmse_cnn = sqrt(mean((out_test - cnn_pred_test).^2));
disp(['CNN均方根误差(RMSE)：', num2str(rmse_cnn)]);
mae_cnn = mean(abs(out_test - cnn_pred_test));
disp(['CNN平均绝对误差（MAE）：',num2str(mae_cnn)])
mre_cnn = mean(abs((out_test - cnn_pred_test)./out_test));
disp(['CNN平均相对误差（MRE）：',num2str(mre_cnn*100),'%'])
corr_cnn = corrcoef(out_test, cnn_pred_test);
r_cnn = corr_cnn(1, 2);
disp(['CNN相关系数（r）：', num2str(r_cnn)]);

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
lstm_pred_test = mapminmax('reverse', Pred_test, ps2);

% 计算预测误差
mse_lstm = mean((lstm_pred_test' - out_test).^2);
rmse_lstm = sqrt(mean((lstm_pred_test' - out_test).^2));
disp(['CNN-LSTM均方根误差 (RMSE): ', num2str(rmse_lstm)]);
mae_lstm = mean(abs(lstm_pred_test' - out_test));
disp(['CNN-LSTM平均绝对误差 (MAE): ', num2str(mae_lstm)])
mre_lstm = mean(abs((lstm_pred_test' - out_test)./out_test));
disp(['CNN-LSTM平均相对误差 (MRE): ', num2str(mre_lstm*100),'%'])
corr_lstm = corrcoef(out_test, lstm_pred_test');
r_lstm = corr_lstm(1, 2);
disp(['CNN-LSTM相关系数 (r): ', num2str(r_lstm)]);
s1_cnn_lstm = rmse_lstm + mae_lstm + mre_lstm + 1/r_lstm;

%% GA参数初始化
iter_num = 100; % 迭代次数
group_num = 40; % 种群规模
cross_rate = 0.6;
mutation_rate = 0.3;

% 原棉质量指标范围
min_in_test = min(features_test');
max_in_test = max(features_test');

num_all = size(features_test, 2); % 辨识参数个数

% 染色体长度
lenchrom = ones(1, num_all);

% 要替换的原棉质量指标序列号
num_replace_feature = 8;

% 要替换的原棉质量指标参数范围
limit = [min_in_test(:,num_replace_feature) * ones(num_all, 1) max_in_test(:,num_replace_feature) * ones(num_all, 1)];

% 初始化种群
for i = 1:group_num
    initial = rand(1, length(lenchrom));  % 产生0-1的随机数
    initial_chrom(i,:) = limit(:,1)' + (limit(:,2) - limit(:,1))'.* initial; % 变成一行染色体的形式
    
    % 染色体替换原棉质量指标参数
    features_test_chrom = features_test;
    features_test_chrom(num_replace_feature, :) = initial_chrom(i, :);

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

    % 初始适应度 - 均方根误差
    prediction_error = sqrt(mean((Pred_test_chrom(end, :) - output_test).^2));
    fitness(i) = 1 / prediction_error;
end

% 初始全局和局部最优解
[global_fitness, bestindex] = max(fitness); % 全局最优适应度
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
        features_test_chrom(num_replace_feature, :) = new_chrom(j,:);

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
    
    % 初始全局最优适应度和平均适应度
    bestfitness_gen(i) = global_fitness;
    avgfitness_gen(i) = sum(new_fitness) / group_num;

end
    
% 返回最优参数
best_params = best_chrom;
disp('最优反演参数为：')
BestInversionParams = best_params

%% 反演再预测 
% IGA反演参数替换对应原棉质量指标
features_test_invert_IGA = input_test(1:14, :);
features_test_invert_IGA(num_replace_feature, :) = best_chrom; % 替换第1个指标

% IGA反演参数反归一化
chrom_denormalized_IGA = mapminmax('reverse', best_chrom, ps1);
chrom_denorm_IGA = chrom_denormalized_IGA(num_replace_feature,:)';
chrom_re_invert_IGA = abs((chrom_denorm_IGA - in_test(:, num_replace_feature))./... 
    in_test(:, num_replace_feature)); % 相对误差

% IGA反演后 - 提取CNN特征/LSTM数据准备
features_input_test_D_invert_IGA  = double(reshape(features_test_invert_IGA, size(features_test_invert_IGA, 1),...
    1, 1, size(features_test_invert_IGA, 2)));
best_features_test_invert_IGA = activations(cnn_net, features_input_test_D_invert_IGA, featureLayer,...
    'OutputAs', 'rows');
best_features_test_invert_IGA = double(best_features_test_invert_IGA)';
combined_input_test_invert_IGA = cat(1, best_features_test_invert_IGA, process_params_test);

% IGA反演后 - LSTM多变量/单输出/单步递归预测
lstm_net = predictAndUpdateState(lstm_net, first_train); % 初始化预测
numTimeStepsTest = numel(combined_input_test_invert_IGA(1,:)); % 时间展开步长度
Pred_test_invert_IGA = [];
for j = 1:numTimeStepsTest
    [lstm_net, Pred_test_invert_IGA(:,j)] = predictAndUpdateState(lstm_net, combined_input_test_invert_IGA(:,j),...
        'ExecutionEnvironment','cpu');
end

% IGA反演后 - 预测值反归一化
pred_test_invert_IGA = mapminmax('reverse', Pred_test_invert_IGA, ps2);

% 计算预测误差
mse_invert_IGA = mean((pred_test_invert_IGA' - out_test).^2);
rmse_invert_IGA = sqrt(mean((pred_test_invert_IGA' - out_test).^2));
disp(['IGA反演均方根误差 (RMSE): ', num2str(rmse_invert_IGA)]);
mae_inert_IGA = mean(abs(pred_test_invert_IGA' - out_test));
disp(['IGA反演平均绝对误差 (MAE): ', num2str(mae_inert_IGA)])
mre_invert_IGA = mean(abs((pred_test_invert_IGA' - out_test)./out_test));
disp(['IGA反演平均相对误差 (MRE): ', num2str(mre_invert_IGA * 100),'%'])
corr_invert_IGA = corrcoef(out_test, pred_test_invert_IGA);
r_invert_IGA = corr_invert_IGA(1, 2);
disp(['IGA反演线性相关系数 (r): ', num2str(r_invert_IGA)]);
s1_invert_IGA = rmse_invert_IGA + mae_inert_IGA + mre_invert_IGA + 1/r_invert_IGA;

%% 反演优化后正演模型预测结果对比
a1 = [1.8696 1.9058 2.1890];
a2 = [1.7650 1.8001 1.8699];
a3 = [1.8085 1.8020 2.1279];
a4 = [1.8652 1.8503 2.1556];

figure;
plot(a1, 'o-', 'LineWidth', 1.2);
hold on;
plot(a2, 's-', 'LineWidth', 1.2);
plot(a3, 'd-', 'LineWidth', 1.2);
plot(a4, '^-', 'LineWidth', 1.2);
% 设置y轴范围
ylim([1.7 2.25])
xticks(1:3);
labels = {'条干CV', '单强CV', '断裂强度'};
xticklabels(labels);
legend('CNN-LSTM', '反演优化纤维平均长度', '反演优化回潮率', '反演优化马克隆值', ...
    'FontSize', 10, 'Location', 'best');
ylabel('S值');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 反演优化后正演模型预测结果对比
a5 = [2.2630 2.1061 2.5959];
a6 = [1.8998 1.9256 2.0653];
a7 = [1.9298 1.9523 2.4461];
a8 = [2.0498 1.9566 2.5302];
a9 = [1.9514 1.9712 2.2251];
a10 = [1.9717 1.9987 2.4967];
a11 = [2.1338 2.0170 2.5636];

% 定义颜色组
deep_colors = {'#7E2F8E', '#0072BD', '#D95319', '#EDB120', '#7E2F8E'}; % 紫、普蓝、暗橘、中黄

figure;
plot(a5, 'o-', 'LineWidth', 1.2, 'Color', deep_colors{1});
hold on;
plot(a6, 's-', 'LineWidth', 1.2, 'Color', deep_colors{2});
plot(a9, 's-.', 'LineWidth', 1.2, 'Color', deep_colors{2});
plot(a7, 'd-', 'LineWidth', 1.2, 'Color', deep_colors{3});
plot(a10, 'd-.', 'LineWidth', 1.2, 'Color', deep_colors{3});
plot(a8, '^-', 'LineWidth', 1.2, 'Color', deep_colors{4});
plot(a11, '^-.', 'LineWidth', 1.2, 'Color', deep_colors{4});

% 设置y轴范围
ylim([1.9 2.7])
xticks(1:3);
labels = {'Yarn CV', 'Yarn Strength CV', 'Yarn Breaking Strength'};
xticklabels(labels);
legend('CNN-LSTM', 'IGA-average fiber length', 'GA-average fiber length', 'IGA-moisture regain',  ...
    'GA-moisture regain', 'IGA-micronaire value', 'GA-micronaire value', ...
    'FontSize', 10, 'Location', 'best');
ylabel('S Values');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
