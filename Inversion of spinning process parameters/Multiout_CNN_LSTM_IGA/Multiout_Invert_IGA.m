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

% 加载CNN模型
load('cnn_net.mat');

% 加载LSTM模型
load('lstm_net.mat');

% 测试集选取部分样本用于参数反演
% CNN数据准备
features_train = input_train(1:14, :); % 原棉质量指标
features_test = input_test(1:14, :);

process_params_train = input_train(15:19, :); % 工序工艺参数
process_params_test = input_test(15:19, :);

% 选取的样本组数
select_num = 42;
shadow = 11;

% 用于参数反演的原棉质量指标样本
features_test_invert = features_test(:,select_num:select_num+shadow);

% 用于参数反演的工艺参数样本
process_params_invert = process_params_test(:,select_num:select_num+shadow);

% 用于参数反演的标签样本
out_test1_invert = out_test1(select_num:select_num+shadow,:);
out_test2_invert = out_test2(select_num:select_num+shadow,:);
out_test3_invert = out_test3(select_num:select_num+shadow,:);

output_test1_invert = output_test1(:,select_num:select_num+shadow);
output_test2_invert = output_test2(:,select_num:select_num+shadow);
output_test3_invert = output_test3(:,select_num:select_num+shadow);

% 提取CNN特征/LSTM数据准备
featureLayer = numel(cnn_net.Layers)-2;
features_input_test_invert_D  = double(reshape(features_test_invert, size(features_test_invert, 1), 1, 1,...
    size(features_test_invert, 2)));
best_features_invert = activations(cnn_net, features_input_test_invert_D, featureLayer, 'OutputAs', 'rows');
best_features_invert = double(best_features_invert)';
combined_input_invert = cat(1, best_features_invert, process_params_invert);

% 单步递归预测
numTimeStepsInvert = numel(combined_input_invert(1,:));
LSTM_Pred_invert = [];
for i = 1:numTimeStepsInvert
    [lstm_net, LSTM_Pred_invert(:,i)] = predictAndUpdateState(lstm_net, combined_input_invert(:,i),...
        'ExecutionEnvironment','cpu');
end
lstm_pred1_invert = mapminmax('reverse', LSTM_Pred_invert(1,:), ps1);
lstm_pred2_invert = mapminmax('reverse', LSTM_Pred_invert(2,:), ps2);
lstm_pred3_invert = mapminmax('reverse', LSTM_Pred_invert(3,:), ps3);

% 计算预测误差
rmse1_invert = sqrt(mean((out_test1_invert - lstm_pred1_invert').^2));
mae1_invert = mean(abs(out_test1_invert - lstm_pred1_invert'));
mre1_invert = mean(abs((out_test1_invert - lstm_pred1_invert')./ out_test1_invert));
corr1_invert = corrcoef(out_test1_invert, lstm_pred1_invert');
r1_invert = corr1_invert(1, 2);
s1_invert = rmse1_invert + mae1_invert + mre1_invert + 1/r1_invert;

rmse2_invert = sqrt(mean((out_test2_invert - lstm_pred2_invert').^2));
mae2_invert = mean(abs(out_test2_invert - lstm_pred2_invert'));
mre2_invert = mean(abs((out_test2_invert - lstm_pred2_invert')./ out_test2_invert));
corr2_invert = corrcoef(out_test2_invert, lstm_pred2_invert');
r2_invert = corr2_invert(1, 2);
s2_invert = rmse2_invert + mae2_invert + mre2_invert + 1/r2_invert;

rmse3_invert = sqrt(mean((out_test3_invert - lstm_pred3_invert').^2));
mae3_invert = mean(abs(out_test3_invert - lstm_pred3_invert'));
mre3_invert = mean(abs((out_test3_invert - lstm_pred3_invert')./ out_test3_invert));
corr3_invert = corrcoef(out_test3_invert, lstm_pred3_invert');
r3_invert = corr3_invert(1, 2);
s3_invert = rmse3_invert + mae3_invert + mre3_invert + 1/r3_invert;

%% 选取BP预测数据用于参数反演
% 加载BP预测数据
load('bp_pred_invert.mat');

% BP预测数据替换原棉质量指标样本
features_test_invert_bp = features_test_invert;
features_test_invert_bp(1,:) = [0.17545 0.74128 0.82403 0.65443 0.69906 0.15870 0.40204 0.36975 0.43607 ...
    0.58375 0.78114 0.49511];
%features_test_invert_bp(6,:) = [0.06922 0.44420 0.70471 0.86207 0.14730 0.65379 0.91057 0.89608 0.36005 ...
    %0.76691 0.82448 0.50398];
%features_test_invert_bp(8,:) = [0.43287 0.44338 0.68476 0.17846 0.64944 0.84674 0.37218 0.86154 0.40527 ...
    %0.24435 0.69552 0.96558];
%features_test_invert_bp(13,:) = [0.27273 0.77497 0.70721 0.12540 0.14008 0.30020 0.58920 0.77967 0.80945 ...
    %0.83519 0.57503 0.93375];

% 提取CNN特征/LSTM数据准备
featureLayer = numel(cnn_net.Layers)-2;
features_input_test_invert_Dbp  = double(reshape(features_test_invert_bp, size(features_test_invert_bp, 1), 1, 1,...
    size(features_test_invert_bp, 2)));
best_features_invert_bp = activations(cnn_net, features_input_test_invert_Dbp, featureLayer, 'OutputAs', 'rows');
best_features_invert_bp = double(best_features_invert_bp)';
combined_input_invert_bp = cat(1, best_features_invert_bp, process_params_invert);

% 单步递归预测
numTimeStepsInvert = numel(combined_input_invert_bp(1,:));
LSTM_Pred_invert_bp = [];
for i = 1:numTimeStepsInvert
    [lstm_net, LSTM_Pred_invert_bp(:,i)] = predictAndUpdateState(lstm_net, combined_input_invert_bp(:,i),...
        'ExecutionEnvironment','cpu');
end
lstm_pred1_invert_bp = mapminmax('reverse', LSTM_Pred_invert_bp(1,:), ps1);
lstm_pred2_invert_bp = mapminmax('reverse', LSTM_Pred_invert_bp(2,:), ps2);
lstm_pred3_invert_bp = mapminmax('reverse', LSTM_Pred_invert_bp(3,:), ps3);

% 计算预测误差
rmse1_invert_bp = sqrt(mean((out_test1_invert - lstm_pred1_invert_bp').^2));
mae1_invert_bp = mean(abs(out_test1_invert - lstm_pred1_invert_bp'));
mre1_invert_bp = mean(abs((out_test1_invert - lstm_pred1_invert_bp')./ out_test1_invert));
corr1_invert_bp = corrcoef(out_test1_invert, lstm_pred1_invert_bp');
r1_invert_bp = corr1_invert_bp(1, 2);
s1_invert_bp = rmse1_invert_bp + mae1_invert_bp + mre1_invert_bp + 1/r1_invert_bp;

rmse2_invert_bp = sqrt(mean((out_test2_invert - lstm_pred2_invert_bp').^2));
mae2_invert_bp = mean(abs(out_test2_invert - lstm_pred2_invert_bp'));
mre2_invert_bp = mean(abs((out_test2_invert - lstm_pred2_invert_bp')./ out_test2_invert));
corr2_invert_bp = corrcoef(out_test2_invert, lstm_pred2_invert_bp');
r2_invert_bp = corr2_invert_bp(1, 2);
s2_invert_bp = rmse2_invert_bp + mae2_invert_bp + mre2_invert_bp + 1/r2_invert_bp;

rmse3_invert_bp = sqrt(mean((out_test3_invert - lstm_pred3_invert_bp').^2));
mae3_invert_bp = mean(abs(out_test3_invert - lstm_pred3_invert_bp'));
mre3_invert_bp = mean(abs((out_test3_invert - lstm_pred3_invert_bp')./ out_test3_invert));
corr3_invert_bp = corrcoef(out_test3_invert, lstm_pred3_invert_bp');
r3_invert_bp = corr3_invert_bp(1, 2);
s3_invert_bp = rmse3_invert_bp + mae3_invert_bp + mre3_invert_bp + 1/r3_invert_bp;

%% IGA参数初始化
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
num_replace_feature = 1;

% 要替换的原棉质量指标参数范围
limit = [min_in_test(:,num_replace_feature) * ones(num_all, 1) max_in_test(:,num_replace_feature) * ones(num_all, 1)];

% 初始化种群
for i = 1:group_num
    initial = rand(1, length(lenchrom));  % 产生0-1的随机数
    initial_chrom(i,:) = limit(:,1)' + (limit(:,2) - limit(:,1))'.* initial; % 变成一行染色体的形式
    
    % 染色体替换原棉质量指标参数
    features_test_chrom = features_test_invert;
    features_test_chrom(num_replace_feature, :) = initial_chrom(i, :);

    % 替换后 - 提取CNN特征/LSTM数据准备
    features_input_test_chrom_D = double(reshape(features_test_chrom, size(features_test_chrom, 1),...
        1, 1, size(features_test_chrom, 2)));
    best_features_test_chrom = activations(cnn_net, features_input_test_chrom_D, featureLayer,...
        'OutputAs', 'rows');
    best_features_test_chrom = double(best_features_test_chrom)';
    combined_input_test_chrom = cat(1, best_features_test_chrom, process_params_invert);

    % 替换后 - 单步递归预测
    numTimeStepsChrom = numel(combined_input_invert(1,:));
    Pred_test_chrom = [];
    for j = 1:numTimeStepsChrom
        [lstm_net, Pred_test_chrom(:,j)] = predictAndUpdateState(lstm_net, combined_input_test_chrom(:,j),...
            'ExecutionEnvironment','cpu');
    end

    % 初始适应度（均方根误差）
    prediction_error1 = sqrt(mean((Pred_test_chrom(1, :) - output_test1_invert).^2));
    prediction_error2 = sqrt(mean((Pred_test_chrom(2, :) - output_test2_invert).^2));
    prediction_error3 = sqrt(mean((Pred_test_chrom(3, :) - output_test3_invert).^2));
    a1 = 0.3; % 条干CV指标权重
    a2 = 0.4; % 单强CV指标权重
    a3 = 0.3; % 断裂强度指标权重
    prediction_error = a1 * prediction_error1 + a2 * prediction_error2 + a3 * prediction_error3;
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
        combined_input_test_chrom = cat(1, best_features_test_chrom, process_params_invert);

        % 替换后 - 单步递归预测
        numTimeStepsChrom = numel(combined_input_invert(1,:));
        Pred_test_chrom = [];
        for k = 1:numTimeStepsChrom
            [lstm_net, Pred_test_chrom(:,k)] = predictAndUpdateState(lstm_net,...
                combined_input_test_chrom(:,k),'ExecutionEnvironment','cpu');
        end

        % 更新适应度
        prediction_error1 = sqrt(mean((Pred_test_chrom(1, :) - output_test1_invert).^2));
        prediction_error2 = sqrt(mean((Pred_test_chrom(2, :) - output_test2_invert).^2));
        prediction_error3 = sqrt(mean((Pred_test_chrom(3, :) - output_test3_invert).^2));
        a1 = 0.3; % 条干CV指标权重
        a2 = 0.4; % 单强CV指标权重
        a3 = 0.3; % 断裂强度指标权重
        prediction_error = a1 * prediction_error1 + a2 * prediction_error2 + a3 * prediction_error3;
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
best_params_IGA = best_chrom;
disp('最优反演参数为：')
BestCottonBlendingRatio = best_params_IGA

%% 反演再预测
% IGA反演参数替换对应原棉质量指标
features_test_invert_IGA = features_test_invert;
features_test_invert_IGA(num_replace_feature, :) = best_chrom; % 替换第1个指标

% IGA反演参数反归一化
chrom_denormalized_IGA = mapminmax('reverse', best_chrom, ps);
chrom_denorm_IGA = chrom_denormalized_IGA(num_replace_feature,:)';
chrom_re_invert_IGA = abs((chrom_denorm_IGA - in_test(select_num:select_num+shadow, num_replace_feature))./... 
    in_test(select_num:select_num+shadow, num_replace_feature)); % 相对误差

% IGA反演后 - 提取CNN特征/LSTM数据准备
features_input_test_D_invert_IGA  = double(reshape(features_test_invert_IGA, size(features_test_invert_IGA, 1),...
    1, 1, size(features_test_invert_IGA, 2)));
best_features_test_invert_IGA = activations(cnn_net, features_input_test_D_invert_IGA, featureLayer,...
    'OutputAs', 'rows');
best_features_test_invert_IGA = double(best_features_test_invert_IGA)';
combined_input_test_invert_IGA = cat(1, best_features_test_invert_IGA, process_params_invert);

% IGA反演后 - 单步递归预测
numTimeStepsInvertIGA = numel(combined_input_test_invert_IGA(1,:)); % 时间展开步长度
Pred_test_invert_IGA = [];
for j = 1:numTimeStepsInvertIGA
    [lstm_net, Pred_test_invert_IGA(:,j)] = predictAndUpdateState(lstm_net, combined_input_test_invert_IGA(:,j),...
        'ExecutionEnvironment','cpu');
end

% IGA反演后 - 预测值反归一化
lstm_test_pred1_invert_IGA = mapminmax('reverse', Pred_test_invert_IGA(1,:), ps1);
lstm_test_pred2_invert_IGA = mapminmax('reverse', Pred_test_invert_IGA(2,:), ps2);
lstm_test_pred3_invert_IGA = mapminmax('reverse', Pred_test_invert_IGA(3,:), ps3);

% IGA反演后 - 计算预测误差
rmse1_invert_IGA = sqrt(mean((out_test1_invert - lstm_test_pred1_invert_IGA').^2));
mae1_invert_IGA = mean(abs(out_test1_invert - lstm_test_pred1_invert_IGA'));
mre1_invert_IGA = mean(abs((out_test1_invert - lstm_test_pred1_invert_IGA')./ out_test1_invert));
corr1_invert_IGA = corrcoef(out_test1_invert, lstm_test_pred1_invert_IGA');
r1_invert_IGA = corr1_invert_IGA(1, 2);
s1_invert_IGA = rmse1_invert_IGA + mae1_invert_IGA + mre1_invert_IGA + 1/r1_invert_IGA;

rmse2_invert_IGA = sqrt(mean((out_test2_invert - lstm_test_pred2_invert_IGA').^2));
mae2_invert_IGA = mean(abs(out_test2_invert - lstm_test_pred2_invert_IGA'));
mre2_invert_IGA = mean(abs((out_test2_invert - lstm_test_pred2_invert_IGA')./ out_test2_invert));
corr2_invert_IGA = corrcoef(out_test2_invert, lstm_test_pred2_invert_IGA');
r2_invert_IGA = corr2_invert_IGA(1, 2);
s2_invert_IGA = rmse2_invert_IGA + mae2_invert_IGA + mre2_invert_IGA + 1/r2_invert_IGA;

rmse3_invert_IGA = sqrt(mean((out_test3_invert - lstm_test_pred3_invert_IGA').^2));
mae3_invert_IGA = mean(abs(out_test3_invert - lstm_test_pred3_invert_IGA'));
mre3_invert_IGA = mean(abs((out_test3_invert - lstm_test_pred3_invert_IGA')./ out_test3_invert));
corr3_invert_IGA = corrcoef(out_test3_invert, lstm_test_pred3_invert_IGA');
r3_invert_IGA = corr3_invert_IGA(1, 2);
s3_invert_IGA = rmse3_invert_IGA + mae3_invert_IGA + mre3_invert_IGA + 1/r3_invert_IGA;

%% 绘制适应度函数值迭代曲线
figure;
plot(1:length(avgfitness_gen), avgfitness_gen,'-.*','LineWidth',1.2);
hold on;
plot(1:length(bestfitness_gen), bestfitness_gen,'-','LineWidth',1.2);
legend('Average Fitness', 'Best Fitness');
xlabel('Iterations');
ylabel('Fitness Values');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
