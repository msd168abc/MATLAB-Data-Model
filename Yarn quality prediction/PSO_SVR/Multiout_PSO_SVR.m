%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(8);
% rng(19);环锭纺纱数据.xlsx;关联度阈值0.65;训练集/测试集划分比例0.8

% 导入数据
orig_data = xlsread('环锭纺纱数据2.xlsx');

% 标准化
[data, ~] = mapminmax(orig_data');
data = data';

multi_features = data(:, 1: end-3); % 混合棉质量指标
multi_labels = data(:, end-2: end); % 成纱质量指标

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

% 筛选混合棉质量指标序列号
grey_gamma_threshold = 0.65; % 关联度阈值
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

% 经筛选后orig_data重新排列
data1 = orig_data(:, end-2: end); 
for i = length(selected_idx):-1:1
    data1 = [orig_data(:, selected_idx(i)), data1];
end

% 划分训练集/测试集
features = data1(:, 1: end-3); % 筛选后的混合棉质量指标
labels = data1(:, end-2: end); % 成纱质量指标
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

% 数据标准化/成纱质量指标提取
[input_train, ps] = mapminmax(in_train');
input_train = input_train';
input_test = mapminmax('apply',in_test', ps);
input_test = input_test';

out_train1 = out_train(:,1); % 条干CV指标
out_test1 = out_test(:,1);
[output_train1, ps1] = mapminmax(out_train1');
output_train1 = output_train1';
output_test1 = mapminmax('apply', out_test1', ps1);
output_test1 = output_test1';

out_train2 = out_train(:,2); % 单强CV指标
out_test2 = out_test(:,2);
[output_train2, ps2] = mapminmax(out_train2');
output_train2 = output_train2';
output_test2 = mapminmax('apply', out_test2', ps2);
output_test2 = output_test2';

out_train3 = out_train(:,3); % 断裂强度指标
out_test3 = out_test(:,3);
[output_train3, ps3] = mapminmax(out_train3');
output_train3 = output_train3';
output_test3 = mapminmax('apply', out_test3', ps3);
output_test3 = output_test3';

%% PSO参数初始化
maxgen = 200; % 迭代次数
sizepop = 30; % 种群规模

% 学习因子
c1 = 2;
c2 = 2;

% 学习因子上下限
c1_max = 2.4;
c1_min = 1.4;
c2_max = 1.6;
c2_min = 0.9;

% 速度上下限
Vmax = 1;
Vmin = -1;

% 位置上下限（多个SVR模型超参数c、g取值范围）
popmax = [5, 5, 5, 5, 5, 5];
popmin = [-5, -5, -5, -5, -5, -5];

% 粒子维度
popdimen = size(popmax,2);

% SVR
num = 10;

% 惯性权重 
wmax = 0.9;
wmin = 0.4;

% 初始化粒子
for i = 1:sizepop
    % 初始化位置
    for j = 1:popdimen
        pop(i,j) = (popmax(j) - popmin(j)) * rand + popmin(j);
    end
    % 初始化速度
    V(i,:) = Vmax * rands(1,popdimen);
    % 初始适应度
    fitness(i) = fitenss_function(input_train, output_train1, output_train2, output_train3, ...
        pop(i,1), pop(i,2), pop(i,3), pop(i,4), pop(i,5), pop(i,6), num);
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
        V(j,:) = w * V(j,:) + c1 * rand * (local_x(j,:) - pop(j,:)) + c2 * rand * (global_x - pop(j,:));
        
        % 速度限制
        V(j,:) = max(min(V(j,:), Vmax), Vmin);
        
        % 位置更新
        pop(j,:) = pop(j,:) + V(j,:);
        
        % 位置限制
        pop(j,:) = max(min(pop(j,:), popmax), popmin);
        
        % 更新适应度
        fitness(j) = fitenss_function(input_train, output_train1, output_train2, output_train3, ...
            pop(j,1), pop(j,2), pop(j,3), pop(j,4), pop(j,5), pop(j,6), num);
        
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
fitnesszbest_pso = global_fitness;
best_params_pso = global_x;

str = sprintf( 'Best c1 = %.4f Best g1 = %.4f Best c2 = %.4f Best g2 = %.4f Best c3 = %.4f Best g3 = %.4f',...
    num^best_params_pso(1), num^best_params_pso(2), num^best_params_pso(3),...
    num^best_params_pso(4), num^best_params_pso(5), num^best_params_pso(6));
disp(str);

%% PSO-SVR模型预测
% 条干CV指标SVR模型
psosvr_model1 = fitrsvm(input_train, output_train1, 'KernelFunction', 'gaussian', ...
    'BoxConstraint', num^best_params_pso(1), 'KernelScale', num^best_params_pso(2));
Predict1_pso_train = predict(psosvr_model1, input_train);
predict1_pso_train = mapminmax('reverse', Predict1_pso_train, ps1);
Predict1_pso_test = predict(psosvr_model1, input_test);
predict1_pso_test = mapminmax('reverse', Predict1_pso_test, ps1);

% 单强CV指标SVR模型
psosvr_model2 = fitrsvm(input_train, output_train2, 'KernelFunction', 'gaussian', ...
    'BoxConstraint', num^best_params_pso(3), 'KernelScale', num^best_params_pso(4));
Predict2_pso_train = predict(psosvr_model2, input_train);
predict2_pso_train = mapminmax('reverse', Predict2_pso_train, ps2);
Predict2_pso_test = predict(psosvr_model2, input_test);
predict2_pso_test = mapminmax('reverse', Predict2_pso_test, ps2);

% 断裂强度指标SVR模型
psosvr_model3 = fitrsvm(input_train, output_train3, 'KernelFunction', 'gaussian', ...
    'BoxConstraint', num^best_params_pso(5), 'KernelScale', num^best_params_pso(6));
Predict3_pso_train = predict(psosvr_model3, input_train);
predict3_pso_train = mapminmax('reverse', Predict3_pso_train, ps3);
Predict3_pso_test = predict(psosvr_model3, input_test);
predict3_pso_test = mapminmax('reverse', Predict3_pso_test, ps3);

%% 计算预测误差
mse1_pso_train = mean((out_train1 - predict1_pso_train).^2);
rmse1_pso_train = sqrt(mean((out_train1 - predict1_pso_train).^2));
mae1_pso_train = mean(abs(out_train1 - predict1_pso_train));
mre1_pso_train = mean(abs((out_train1 - predict1_pso_train)./ out_train1));
corr1_pso_train = corrcoef(out_train1, predict1_pso_train);
r1_pso_train = corr1_pso_train(1, 2);

mse1_pso_test = mean((out_test1 - predict1_pso_test).^2);
rmse1_pso_test = sqrt(mean((out_test1 - predict1_pso_test).^2));
mae1_pso_test = mean(abs(out_test1 - predict1_pso_test));
mre1_pso_test = mean(abs((out_test1 - predict1_pso_test)./ out_test1));
corr1_pso_test = corrcoef(out_test1, predict1_pso_test);
r1_pso_test = corr1_pso_test(1, 2);

mse2_pso_train = mean((out_train2 - predict2_pso_train).^2);
rmse2_pso_train = sqrt(mean((out_train2 - predict2_pso_train).^2));
mae2_pso_train = mean(abs(out_train2 - predict2_pso_train));
mre2_pso_train = mean(abs((out_train2 - predict2_pso_train)./ out_train2));
corr2_pso_train = corrcoef(out_train2, predict2_pso_train);
r2_pso_train = corr2_pso_train(1, 2);

mse2_pso_test = mean((out_test2 - predict2_pso_test).^2);
rmse2_pso_test = sqrt(mean((out_test2 - predict2_pso_test).^2));
mae2_pso_test = mean(abs(out_test2 - predict2_pso_test));
mre2_pso_test = mean(abs((out_test2 - predict2_pso_test)./ out_test2));
corr2_pso_test = corrcoef(out_test2, predict2_pso_test);
r2_pso_test = corr2_pso_test(1, 2);

mse3_pso_train = mean((out_train3 - predict3_pso_train).^2);
rmse3_pso_train = sqrt(mean((out_train3 - predict3_pso_train).^2));
mae3_pso_train = mean(abs(out_train3 - predict3_pso_train));
mre3_pso_train = mean(abs((out_train3 - predict3_pso_train)./ out_train3));
corr3_pso_train = corrcoef(out_train3, predict3_pso_train);
r3_pso_train = corr3_pso_train(1, 2);

mse3_pso_test = mean((out_test3 - predict3_pso_test).^2);
rmse3_pso_test = sqrt(mean((out_test3 - predict3_pso_test).^2));
mae3_pso_test = mean(abs(out_test3 - predict3_pso_test));
mre3_pso_test = mean(abs((out_test3 - predict3_pso_test)./ out_test3));
corr3_pso_test = corrcoef(out_test3, predict3_pso_test);
r3_pso_test = corr3_pso_test(1, 2);

%% 结果可视化
% 粒子适应度曲线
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

% 训练集预测结果对比
figure;
subplot(2,1,1)
plot(1:length(out_train2), out_train2,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(out_train2), predict2_pso_train,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','PSO-SVR');
xlabel('Sample Numbers');
ylabel('Yarn Strength CV');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
subplot(2,1,2)
plot(1:length(out_train3), out_train3,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(out_train3), predict3_pso_train,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','PSO-SVR');
xlabel('Sample Numbers');
ylabel('Yarn Breaking Strength');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

% 测试集预测结果对比
figure;
subplot(2,1,1)
plot(1:length(out_test2), out_test2,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(out_test2), predict2_pso_test,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','PSO-SVR');
xlabel('Sample Numbers');
ylabel('Yarn Strength CV');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;
subplot(2,1,2)
plot(1:length(out_test3), out_test3,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(out_test3), predict3_pso_test,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','PSO-SVR');
xlabel('Sample Numbers');
ylabel('Yarn Breaking Strength');
box on; % 显示所有边框
set(gca, 'box', 'off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 误差数据
% 训练集误差数据
train_errors = [
    mse2_pso_train, rmse2_pso_train, mae2_pso_train, mre2_pso_train, r2_pso_train;
    mse3_pso_train, rmse3_pso_train, mae3_pso_train, mre3_pso_train, r3_pso_train;
];

% 测试集误差数据
test_errors = [
    mse2_pso_test, rmse2_pso_test, mae2_pso_test, mre2_pso_test, r2_pso_test;
    mse3_pso_test, rmse3_pso_test, mae3_pso_test, mre3_pso_test, r3_pso_test;
];

%% 定义适应度函数（均方根误差）
function error = fitenss_function(input_train, output_train1, output_train2, output_train3, ...
    c1, g1, c2, g2, c3, g3, num)

% 条干CV指标SVR模型
model1 = fitrsvm(input_train, output_train1, 'KernelFunction', ...
    'gaussian','BoxConstraint', num^c1, 'KernelScale', num^g1);
Predict1 = predict(model1, input_train);
error1 = sqrt(mean((output_train1 - Predict1).^2));

% 单强CV指标SVR模型
model2 = fitrsvm(input_train, output_train2, 'KernelFunction', ...
    'gaussian','BoxConstraint', num^c2, 'KernelScale', num^g2);
Predict2 = predict(model2, input_train);
error2 = sqrt(mean((output_train2 - Predict2).^2));

% 断裂强度指标SVR模型
model3 = fitrsvm(input_train, output_train3, 'KernelFunction', ...
    'gaussian','BoxConstraint', num^c3, 'KernelScale', num^g3);
Predict3 = predict(model3, input_train);
error3 = sqrt(mean((output_train3 - Predict3).^2));

a1 = 0.6; % 条干CV指标权重
a2 = 0.2; % 单强CV指标权重
a3 = 0.2; % 断裂强度指标权重
error = a1 * error1 + a2 * error2 + a3 * error3;

end
