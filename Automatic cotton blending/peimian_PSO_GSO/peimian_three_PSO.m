tic;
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

% 用于配棉的原棉质量指标样本
pei_test = in_test(:,1:14);
features_test_pei = pei_test(18:37,:);

% 用于配棉的单价和库存样本
prices_in_test = prices(idx_test, :);
prices_test_pei = prices_in_test(18:37,:);
stocks_in_test = stocks(idx_test, :);
stocks_test_pei = stocks_in_test(18:37,:);

% 用于配棉的标签样本
out_test1 = out_test(:,1);
out_test1_pei = out_test1(18:37,:);
out_test2 = out_test(:,2);
out_test2_pei = out_test2(18:37,:);
out_test3 = out_test(:,3);
out_test3_pei = out_test3(18:37,:);

% 用于计算配棉成纱质量的输入
features_test = input_test(1:14, :);
features_test = features_test(:,18:37);
process_params_test = input_test(15:19, :);
process_params_test = process_params_test(:,18:37);

% 用于计算配棉成纱质量的输出样本
y_test1 = output_test1(:,18:37);
y_test2 = output_test2(:,18:37);
y_test3 = output_test3(:,18:37);

% 用于配棉的原棉质量指标和成纱质量指标重组
orig_data = horzcat(features_test_pei,out_test1_pei,out_test2_pei,out_test3_pei);

% 标准化
[data1, ~] = mapminmax(orig_data');
data1 = data1';

multi_features = data1(:, 1: end-3); % 原棉质量指标
multi_labels = data1(:, end-2: end); % 成纱质量指标

% 初始化灰色关联度
grey_gamma_values = zeros(size(multi_labels, 2), size(multi_features, 2));

% 计算混合棉质量指标与成纱质量指标之间的灰色关联度
a = 0.5; % 分辨系数
for i = 1:size(multi_labels, 2)
    % 绝对值矩阵
    abs_data = abs(multi_features - multi_labels(:, i));
    d_max = max(max(abs_data));
    d_min = min(min(abs_data));
    % 关联系数
    laimte = (d_min + a * d_max) ./ (abs_data + a * d_max);
    grey_gamma = mean(laimte);
    grey_gamma_values(i,:) = grey_gamma;
end

% 原棉质量指标权重
m = sum(grey_gamma_values); % 每一列求和 
mm = m / sum(m); % 每一列占所有列的比例

prices_test = prices_test_pei; % 用于配棉的原棉批次单价
stocks_test = stocks_test_pei; % 用于配棉的原棉批次总库存
stocks_restriction = stocks_test * 0.02; % 用于配棉的原棉批次总库存约束

bestq_in_test = mean(features_test_pei); % 最优原棉质量指标(平均值)
maxq_in_test = [inf inf inf 42.16 1330.8 7.6 15.10 4.72 0.92 3.18 11.42 6356 inf 2.8];
minq_in_test = [27.70 30.70 33.20 33.33 1021.6 5.2 0 3.85 0.84 2.06 8.64 5379 28.05 0];

a1 = 0.6; % 原棉成本权重
a2 = 0.2; % 混合棉质量指标权重
a3 = 0.2; % 成纱质量指标权重

% 加载CNN模型
load('cnn_net.mat');

% 加载LSTM模型
load('lstm_net.mat');

% 提取CNN特征/LSTM数据准备
featureLayer = numel(cnn_net.Layers)-2;
features_input_test_D  = double(reshape(features_test, size(features_test, 1), 1, 1,...
    size(features_test, 2)));
best_features_test = activations(cnn_net, features_input_test_D, featureLayer, 'OutputAs', 'rows');
best_features_test = double(best_features_test)';
combined_input_test = cat(1, best_features_test, process_params_test);

% 单步递归预测
numTimeSteps = numel(combined_input_test(1,:));
Pred_test = [];
for l = 1:numTimeSteps
    [lstm_net, Pred_test(:,l)] = predictAndUpdateState(lstm_net, combined_input_test(:,l),...
        'ExecutionEnvironment','cpu');
end

% 计算预测误差
lstm_error1 = abs(Pred_test(1, :) - y_test1);
lstm_error2 = abs(Pred_test(2, :) - y_test2);
lstm_error3 = abs(Pred_test(3, :) - y_test3);
b1 = 0.6; % 条干CV指标权重
b2 = 0.2; % 单强CV指标权重
b3 = 0.2; % 断裂强度指标权重
lstm_error = b1 * lstm_error1 + b2 * lstm_error2 + b3 * lstm_error3;

%% PSO参数初始化
maxgen = 10000; % 迭代次数
sizepop = 150; % 种群规模

% 学习因子
c1 = 2;
c2 = 2;

% 学习因子上下限
c1_max = 2.4;
c1_min = 1.4;
c2_max = 1.6;
c2_min = 0.9;

% 速度上下限
Vmax = 0.0002;
Vmin = -0.0002;

% 权重上下限 
wmax = 0.9;
wmin = 0.4;

% 粒子维度
popdimen = size(orig_data, 1);

% 位置上下限
for i = 1:popdimen
    popmax(i) = stocks_restriction(i) - 0.01;
    popmin(i) = 0.01;
end

% 配棉用量
total_weight = 0.7 * sum(stocks_restriction);

% 初始化种群
for i = 1:sizepop
    % 初始化粒子
    for j = 1:popdimen
        pop(i,j) = max(popmin(j), min(popmax(j), (popmax(j) - popmin(j)) * rand + popmin(j)));
    end
    
    % 总重量约束
    scaling_factor = total_weight / sum(pop(i,:)); % 缩放因子
    pop(i,:) = pop(i,:) * scaling_factor; % 重新分配粒子的值
    
    % 初始化速度
    V(i,:) = Vmax * rands(1,popdimen);
    
    % 混合棉平均质量指标
    u(i,:) = pop(i,:) / sum(pop(i,:)); % 混合棉重量占比
    q_mean(i,:) = u(i,:) * features_test_pei;

    % 混合棉平均质量指标约束
    for k = 1:size(q_mean,2)
        q_mean(:,k) = max(min(q_mean(:,k), maxq_in_test(:,k)), minq_in_test(:,k));
    end

    % 计算总成本
    all_costs(i,:) = pop(i,:) * prices_test * 1000;
    min_cost = min(all_costs);
    max_cost = max(all_costs);
    normalized_all_costs = (all_costs - min_cost) / (max_cost - min_cost); % 归一化总成本

    % 计算混合棉质量指标误差
    q_mean_error(i,:) = abs(q_mean(i,:) - bestq_in_test) * mm';
    min_mean_error = min(q_mean_error);
    max_mean_error = max(q_mean_error);
    normalized_q_mean_error = (q_mean_error - min_mean_error) / ...
        (max_mean_error - min_mean_error); % 归一化混合棉质量指标误差

    % 计算综合成纱质量预测误差
    predict_errors(i,:) = pop(i,:) * lstm_error';
    min_predict_error = min(predict_errors);
    max_predict_error = max(predict_errors);
    normalized_predict_errors = (predict_errors - min_predict_error) / ...
        (max_predict_error - min_predict_error); % 归一化综合成纱质量预测误差
    
    % 初始适应度
    fitness = a1 * normalized_all_costs + a2 * normalized_q_mean_error + ...
        a3 * normalized_predict_errors;

end

% 初始全局和局部最优解
[global_fitness, bestindex] = min(fitness); % 全局最优适应度
global_x = pop(bestindex,:); % 全局最优解

local_fitness = fitness; % 个体最优适应度
local_x = pop; % 个体最优解

% 每一代种群的平均适应度
avgfitness_gen = zeros(1, maxgen);

%% 迭代寻优
for i = 1:maxgen
    for j = 1:sizepop
        % 动态线性调整学习因子
        c1 = c1_max - c1_min * i / maxgen;
        c2 = c2_min + c2_max * i / maxgen;
        
        % 线性递减惯性权重
        w = wmax - (wmax - wmin) * i / maxgen;
        
        % 速度更新
        V(j,:) = w * V(j,:) + c1 * rand * (local_x(j,:) - pop(j,:)) + ...
            c2 * rand * (global_x - pop(j,:));
        
        % 速度限制
        V(j,:) = max(min(V(j,:), Vmax), Vmin);
        
        % 位置更新
        pop(j,:) = pop(j,:) + V(j,:);
        
        % 位置限制(库存约束)
        for k = 1:popdimen
            pop(:,k) = max(min(pop(:,k), popmax(:,k)), popmin(:,k));
        end
        
        % 总重量约束
        scaling_factor = total_weight / sum(pop(j,:)); % 缩放因子
        pop(j,:) = pop(j,:) * scaling_factor; % 重新分配粒子的值
        
        % 混合棉平均质量指标
        u(j,:) = pop(j,:) / sum(pop(j,:)); % 混合棉重量占比
        q_mean(j,:) = u(j,:) * features_test_pei;
        
        % 混合棉平均质量指标约束
        for k = 1:size(q_mean, 2)
            q_mean(:, k) = max(min(q_mean(:, k), maxq_in_test(:, k)), minq_in_test(:, k));
        end
        
        % 计算总成本
        all_costs(j,:) = pop(j,:) * prices_test * 1000;
        min_cost = min(all_costs);
        max_cost = max(all_costs);
        normalized_all_costs = (all_costs - min_cost) / (max_cost - min_cost); % 归一化总成本
        
        % 计算混合棉质量指标误差
        q_mean_error(j,:) = abs(q_mean(j,:) - bestq_in_test) * mm';
        min_mean_error = min(q_mean_error);
        max_mean_error = max(q_mean_error);
        normalized_q_mean_error = (q_mean_error - min_mean_error) / ...
            (max_mean_error - min_mean_error); % 归一化混合棉质量指标误差
        
        % 计算综合成纱质量预测误差
        predict_errors(j,:) = pop(j,:) * lstm_error';
        min_predict_error = min(predict_errors);
        max_predict_error = max(predict_errors);
        normalized_predict_errors = (predict_errors - min_predict_error) / ...
            (max_predict_error - min_predict_error); % 归一化综合成纱质量预测误差
        
        % 更新适应度
        fitness = a1 * normalized_all_costs + a2 * normalized_q_mean_error + ...
            a3 * normalized_predict_errors;
        
        % 个体最优更新
        if local_fitness(j) > fitness(j)
            local_fitness(j) = fitness(j);
            local_x(j,:) = pop(j,:);
        end
        
        % 群体最优更新
        if global_fitness > fitness(j)
            global_fitness = fitness(j);
            global_x = pop(j,:);
        end
        
    end
    
    % 记录每一代的全局最优适应度和平均适应度
    bestfitness_gen(i) = global_fitness;
    avgfitness_gen(i) = sum(fitness)/sizepop;
    
end

% 返回最优参数
best_params = global_x;
disp('PSO最优配棉比重为：')
BestCottonBlendingRatio = best_params

u_best = best_params / sum(best_params);
q_mean_best = u_best * features_test_pei;
disp('PSO最优混合棉平均质量指标为：')
BestMixedCottonQualityIndicator = q_mean_best

best_predict_error = best_params * lstm_error';
disp('PSO最优综合成纱质量预测误差为：')
YarnQualitiesPredictErrors = best_predict_error

%% 结果可视化
% 适应度曲线
figure;
plot(1:length(avgfitness_gen), avgfitness_gen,'-','LineWidth',1.2);
hold on;
plot(1:length(bestfitness_gen), bestfitness_gen,'--','LineWidth',1.2);
legend('PSO算法平均适应度','PSO算法最佳适应度');
xlabel('迭代次数');
ylabel('适应度值');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

toc;
disp(['运行时间: ',num2str(toc)]);