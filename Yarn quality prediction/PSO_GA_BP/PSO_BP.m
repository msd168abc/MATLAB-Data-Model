%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(83);

% 导入数据
orig_data = xlsread('条干CV.xlsx');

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
grey_gamma_threshold = 0.65;
[~, idx] = sort(grey_gamma,'descend'); 
selected_idx = idx(grey_gamma(idx) > grey_gamma_threshold);

% 从orig_data中提取筛选后的列
data1 = orig_data(:, end); 
data1 = [orig_data(:, selected_idx), data1];

% 划分训练集/测试集
features = data1(:, 1:end-1);   
labels = data1(:, end); % 最后一列为标签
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
[input_train, ps1] = mapminmax(in_train', 0,1);
input_test = mapminmax('apply',in_test', ps1);

[output_train, ps2] = mapminmax(out_train', 0,1);
output_test = mapminmax('apply', out_test', ps2);

%% BP模型训练和预测
% 节点个数
inputnum = size(input_train,1);
hiddennum = 6;
outputnum = size(output_train,1);

% 创建BP神经网络
net = newff(input_train, output_train, hiddennum,{'tansig', 'purelin'},'trainlm');

% 设置训练参数
net.trainParam.epochs = 100; % 训练步数
net.trainParam.lr = 0.1; % 学习率
net.trainParam.goal = 0.001; % 训练目标
net.trainParam.showWindow = false; % 禁用训练过程图

% 网络训练
net = train(net, input_train, output_train);

% 预测
Predict1 = sim(net, input_train);
predict1 = mapminmax('reverse', Predict1', ps2);

Predict2 = sim(net, input_test);
predict2 = mapminmax('reverse', Predict2', ps2);

%% PSO参数初始化
maxgen = 200;
sizepop = 30;

% 学习因子
c1 = 2;
c2 = 2;

% 学习因子上下限
c1_max = 2.4;
c1_min = 1.4;
c2_max = 1.6;
c2_min = 0.9;

% 速度上下限
Vmax = 0.5;
Vmin = -0.5;

numall = inputnum * hiddennum + hiddennum + hiddennum * outputnum + outputnum; % 粒子维度（网络总参数）

% 位置上下限（权重、阈值范围）
popmax = 1;
popmin = -1;

% 惯性权重 
wmax = 0.9;
wmin = 0.4;

% 初始化粒子
for i=1:sizepop
    pop(i,:) = popmax * rands(1, numall);
    V(i,:) = Vmax * rands(1, numall);
    % 初始适应度
    fitness(i) = fitness_function(pop(i,:), inputnum, hiddennum, outputnum, input_train, output_train);
end

% 初始全局和局部最优解
[global_fitness, bestindex] = min(fitness); % 全局最优适应度
global_x = pop(bestindex,:); % 全局最优解

local_fitness = fitness; % 个体最优适应度
local_x = pop; % 个体最优解

% 每一代种群的平均适应度
avgfitness_gen = zeros(1, maxgen);

%% 迭代寻优
for i=1:maxgen
    for j=1:sizepop
        % 动态线性调整学习因子
        c1 = c1_max - c1_min * i / maxgen;
        c2 = c2_min + c2_max * i / maxgen;
        
        % 线性递减惯性权重
        w = wmax - (wmax - wmin) * i/ maxgen;
        
        % 速度更新
        V(j,:) = w * V(j,:) + c1 * rand * (local_x(j,:) - pop(j,:)) + c2 * rand * (global_x - pop(j,:));
        
        % 速度限制
        V(j,:) = max(min(V(j,:), Vmax), Vmin);
        
        % 位置更新
        pop(j,:) = pop(j,:) + V(j,:);
        
        % 位置限制
        pop(j,:) = max(min(pop(j,:), popmax), popmin);
        
        % 更新适应度
        fitness(j) = fitness_function(pop(j,:), inputnum, hiddennum, outputnum, input_train, output_train);
        
        % 个体最优更新
        if local_fitness(j) > fitness(j)
            local_x(j,:) = pop(j,:);
            local_fitness(j) = fitness(j);
        end
        
        % 群体最优更新
        if global_fitness > fitness(j)
            golbal_x = pop(j,:);
            global_fitness = fitness(j);
        end
        
    end
    
    % 记录每一代的全局最优适应度和平均适应度
    bestfitness_gen(i)=global_fitness;
    avgfitness_gen(i) = sum(fitness)/sizepop;
    
end

% 返回最优参数
best_params_pso = global_x;

%% PSO-BP模型训练/预测
% 提取最优权重和阈值
w1 = best_params_pso(1: inputnum * hiddennum); % 输入层到隐含层权重
B1 = best_params_pso(inputnum * hiddennum + 1 : inputnum * hiddennum + hiddennum); % 隐含层阈值
w2 = best_params_pso(inputnum * hiddennum + hiddennum + 1 : inputnum * hiddennum...
    + hiddennum + hiddennum * outputnum); % 隐含层到输出层的权重
B2 = best_params_pso(inputnum * hiddennum + hiddennum + hiddennum * outputnum + 1 : inputnum * hiddennum...
    + hiddennum + hiddennum * outputnum + outputnum); % 输出层阈值

% 创建BP神经网络
net1 = newff(input_train, output_train, hiddennum, {'tansig','purelin'},'trainlm');

% 网络权值赋值
net1.iw{1,1} = reshape(w1, hiddennum, inputnum); % 保存w1数据（hiddennum * inputnum矩阵）
net1.lw{2,1} = reshape(w2, outputnum, hiddennum); % 保存w2数据
net1.b{1} = reshape(B1, hiddennum, 1); % 保存B1数据
net1.b{2} = reshape(B2, outputnum, 1); % 保存B2数据

% 设置训练参数
net1.trainParam.epochs = 20;
net1.trainParam.lr = 0.1;
net1.trainParam.goal = 0.001;
net1.trainParam.showWindow = false;

% 训练
net1 = train(net1, input_train, output_train);

Predict1_pso = sim(net1, input_train);
predict1_pso = mapminmax('reverse', Predict1_pso', ps2);

Predict2_pso = sim(net1, input_test);
predict2_pso = mapminmax('reverse', Predict2_pso', ps2);

%% 计算预测误差
mse_train = mean((out_train - predict1).^2);
rmse_train = sqrt(mean((out_train - predict1).^2));
mae_train = mean(abs(out_train - predict1));
mre_train = mean(abs((out_train - predict1)./ out_train));
mape_train = mean(abs((out_train - predict1)./ out_train));
corr_train = corrcoef(out_train, predict1);
r_train = corr_train(1, 2);

mse_test = mean((out_test - predict2).^2);
rmse_test = sqrt(mean((out_test - predict2).^2));
mae_test = mean(abs(out_test - predict2));
mre_test = mean(abs((out_test - predict2)./ out_test));
corr_test = corrcoef(out_test, predict2);
r_test = corr_test(1, 2);

mse_pso_train = mean((out_train - predict1_pso).^2);
rmse_pso_train = sqrt(mean((out_train - predict1_pso).^2));
mae_pso_train = mean(abs(out_train - predict1_pso));
mre_pso_train = mean(abs((out_train - predict1_pso)./ out_train));
corr_pso_train = corrcoef(out_train, predict1_pso);
r_pso_train = corr_pso_train(1, 2);

mse_pso_test = mean((out_test - predict2_pso).^2);
rmse_pso_test = sqrt(mean((out_test - predict2_pso).^2));
mae_pso_test = mean(abs(out_test - predict2_pso));
mre_pso_test = mean(abs((out_test - predict2_pso)./ out_test));
corr_pso_test = corrcoef(out_test, predict2_pso);
r_pso_test = corr_pso_test(1, 2);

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

% 训练集预测图像
figure;
plot(1:length(out_train), out_train, '-.*', 'LineWidth', 1.2); 
hold on;
plot(1:length(out_train), predict1, '-', 'LineWidth', 1.2);
plot(1:length(out_train), predict1_pso, '-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','BP','PSO-BP');
xlabel('Sample Numbers');
ylabel('Yarn CV');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

% 测试集预测结果对比
figure;
plot(1:length(out_test), out_test,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(out_test), predict2,'-', 'LineWidth', 1.2);
plot(1:length(out_test), predict2_pso,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','BP','PSO-BP');
xlabel('Sample Numbers');
ylabel('Yarn CV');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 误差数据
% 训练集误差数据
train_errors = [
    mse_train, rmse_train, mae_train, mre_train, r_train;
    mse_pso_train, rmse_pso_train, mae_pso_train, mre_pso_train, r_pso_train;
];

% 测试集误差数据
test_errors = [
    mse_test, rmse_test, mae_test, mre_test, r_test;
    mse_pso_test, rmse_pso_test, mae_pso_test, mre_pso_test, r_pso_test;
];

%% 定义适应度函数（均方根误差）
function error = fitness_function(pop, inputnum, hiddennum, outputnum, input_train, output_train)

% 提取权重和阈值
w1 = pop(1: inputnum * hiddennum); % 输入层到隐含层权重
B1 = pop(inputnum * hiddennum + 1 : inputnum * hiddennum + hiddennum); % 隐含层阈值
w2 = pop(inputnum * hiddennum + hiddennum + 1 : inputnum * hiddennum...
    + hiddennum + hiddennum * outputnum); % 隐含层到输出层的权重
B2 = pop(inputnum * hiddennum + hiddennum + hiddennum * outputnum + 1 : inputnum * hiddennum...
    + hiddennum + hiddennum * outputnum + outputnum); % 输出层阈值

% 创建BP神经网络
net = newff(input_train, output_train, hiddennum, {'tansig','purelin'},'trainlm');

% 网络权值赋值
net.iw{1,1} = reshape(w1, hiddennum, inputnum); % 保存w1数据（hiddennum * inputnum矩阵）
net.lw{2,1} = reshape(w2, outputnum, hiddennum); % 保存w2数据
net.b{1} = reshape(B1, hiddennum, 1); % 保存B1数据
net.b{2} = reshape(B2, outputnum, 1); % 保存B2数据

% 设置训练参数
net.trainParam.epochs = 20;
net.trainParam.lr = 0.1;
net.trainParam.goal = 0.001;
net.trainParam.showWindow = false;

% 训练
net = train(net, input_train, output_train);

% 预测
an = sim(net, input_train);

% 计算误差
error = sqrt(mean((an - output_train).^2));
% error = abs(an - output_train);
% error = mean(abs(an - output_train));
end
