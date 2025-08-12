tic;
%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(19);

% 导入数据
orig_data = xlsread('配棉数据.xlsx');

% 标准化
[data, ~] = mapminmax(orig_data');
data = data';

multi_features = data(:, 1: end-5); % 原棉质量指标
multi_labels = data(:, end-4: end-2); % 成纱质量指标

% 初始化灰色关联度
grey_gamma_values = zeros(size(multi_labels, 2), size(multi_features, 2));

% 计算原棉质量指标与成纱质量指标之间的灰色关联度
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

% 筛选原棉质量指标序列号
grey_gamma_threshold = 0.66; % 关联度阈值
selected_idx = 1:size(multi_features, 2); % 初始化序列号
for i = 1:size(multi_features, 2) % 列循环
    keep_column = false; % 用于标记是否保留当前列
    for j = 1:size(multi_labels, 2) % 行循环
        if grey_gamma_values(j, i) > grey_gamma_threshold
            % 如果在每一列的灰色关联度中有1个值大于阈值，标记保留当前列
            keep_column = true;
            break; % 跳出行循环
        end
    end
    if ~keep_column
        % 如果不保留当前列，将其从selected_idx中移除
        selected_idx = setdiff(selected_idx, i);
    end
end

% 从grey_gamma_values中提取筛选后的列
grey_gamma_final = grey_gamma_values(:, selected_idx);

% 从orig_data中提取筛选后的列
data1 = orig_data(:, end-4: end); 
data1 = [orig_data(:, selected_idx), data1];

% 划分训练集/测试集
features = data1(:, 1: end-5); % 筛选后的原棉质量指标

prices = data1(:, end-1); % 原棉批号单价
stocks = data1(:, end); % 原棉批号库存
labels = data1(:, end-4: end-2); % 成纱质量指标

% 原棉质量指标权重
m = sum(grey_gamma_final); % 每一列求和 
mm = m / sum(m); % 每一列占所有列的比例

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

prices_test = prices(idx_test); % 测试的原棉批次单价
stocks_test = stocks(idx_test); % 测试的原棉批次总库存
stocks_restriction = stocks_test * 0.02; % 测试的原棉批次总库存约束

bestq_in_test = mean(in_test); % 最优原棉质量指标(平均值)
maxq_in_test = [83.86 inf 4.77 76.25 0.97 79.69 0.92 2.10 19.28 9.46 3.18 0.78]; % 原棉质量指标最大值
minq_in_test = [83.39 29.42 3.85 0 0 70.80 0.85 0 0 7.49 0 0]; % 原棉质量指标最小值

a1 = 0.7; % 原棉成本权重
a2 = 0.3; % 混合棉质量指标权重
a3 = 0.1; % 成纱质量指标权重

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
Vmax = 0.0001;
Vmin = -0.0001;

% 权重上下限 
wmax = 0.9;
wmin = 0.4;

% 粒子维度
popdimen = size(in_test, 1);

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
    
%     % 位置限制(库存约束)
%     for k = 1:popdimen
%         pop(i,k) = max(min(pop(i,k), popmax(k)), popmin(k));
%     end

    % 总重量约束
    scaling_factor = total_weight / sum(pop(i,:)); % 缩放因子
    pop(i,:) = pop(i,:) * scaling_factor; % 重新分配粒子的值
    
    % 初始化速度
    V(i,:) = Vmax * rands(1,popdimen);
    
    % 混合棉平均质量指标
    u(i,:) = pop(i,:) / sum(pop(i,:)); % 混合棉重量占比
    q_mean(i,:) = u(i,:) * in_test;
    
    % 混合棉平均质量指标约束
    for k = 1:size(q_mean,2)
        q_mean(:,k) = max(min(q_mean(:,k), maxq_in_test(:,k)), minq_in_test(:,k));
    end
    
    % 计算总成本
    all_costs(i,:) = pop(i,:) * prices_test * 1000;
    min_cost = min(all_costs);
    max_cost = max(all_costs);
    normalized_costs = (all_costs - min_cost) / (max_cost - min_cost); % 归一化总成本
    
    % 计算混合棉质量指标误差
    mean_error(i,:) = abs(q_mean(i,:) - bestq_in_test) * mm';
    min_mean_error = min(mean_error);
    max_mean_error = max(mean_error);
    normalized_mean_error = (mean_error - min_mean_error) / ...
        (max_mean_error - min_mean_error); % 归一化混合棉质量指标误差
    
    % 初始适应度
    fitness = a1 * normalized_costs + a2 * normalized_mean_error;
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
        
%         % 位置限制(库存约束)
%         for k = 1:popdimen
%             pop(j,k) = max(min(pop(j,k), popmax(k)), popmin(k));
%         end
        
        % 总重量约束
        scaling_factor = total_weight / sum(pop(j,:)); % 缩放因子
        pop(j,:) = pop(j,:) * scaling_factor; % 重新分配粒子的值
        
        % 混合棉平均质量指标
        u(j,:) = pop(j,:) / sum(pop(j,:)); % 混合棉重量占比
        q_mean(j, :) = u(j,:) * in_test; 
        
        % 混合棉平均质量指标约束
        for k = 1:size(q_mean, 2)
            q_mean(:, k) = max(min(q_mean(:, k), maxq_in_test(:, k)), minq_in_test(:, k));
        end
        
        % 计算总成本
        all_costs(j, :) = pop(j, :) * prices_test * 1000;
        min_cost = min(all_costs);
        max_cost = max(all_costs);
        normalized_costs = (all_costs - min_cost) / (max_cost - min_cost); % 归一化总成本
        
        % 计算混合棉质量指标误差
        mean_error(j, :) = abs(q_mean(j, :) - bestq_in_test) * mm';
        min_mean_error = min(mean_error);
        max_mean_error = max(mean_error);
        normalized_mean_error = (mean_error - min_mean_error) / ...
            (max_mean_error - min_mean_error); % 归一化混合棉质量指标误差
        
        % 更新适应度
        fitness = a1 * normalized_costs + a2 * normalized_mean_error;
        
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
best_params_pso = global_x;
disp('PSO配棉用量为：')
BestCottonBlendingRatio_pso = best_params_pso

% 总成本
all_costs_pso = best_params_pso * prices_test * 1000

% 混合棉质量指标误差
u_pso = best_params_pso / sum(best_params_pso);
q_mean_pso = u_pso * in_test
mean_error_pso = abs(q_mean_pso - bestq_in_test) * mm'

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