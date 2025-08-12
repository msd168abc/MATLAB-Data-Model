tic;
%% 数据预处理
clc;clear;close all

% 设置随机数种子
rng(8);

% 导入数据
orig_data = xlsread('条干CV2.xlsx');

% 标准化
[data, ~] = mapminmax(orig_data');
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
[input_train, ps1] = mapminmax(in_train');
input_train = input_train';
input_test = mapminmax('apply',in_test', ps1);
input_test = input_test';

[output_train, ps2] = mapminmax(out_train');
output_train = output_train';
output_test = mapminmax('apply', out_test', ps2);
output_test = output_test';

%% 网格搜索SVR模型训练/预测
v = 3;
c_range = -4:0.5:4;
g_range = -4:0.5:4;
min_error = inf;
eps=10^(-4);
bestc = 0;
bestg = 0;

for i = 1:numel(c_range)
    for j = 1:numel(g_range)
        ci = 2^c_range(i);
        gi = 2^g_range(j);

        cmd = ['-v ',num2str(v),' -c ',num2str(ci),' -g ',num2str(gi),' -s 3 -p 0.01'];
        error = svmtrain(output_train, input_train, cmd);

        if error < min_error
           min_error = error;
           bestc = ci;
           bestg = gi;
        end
        
       % 误差阈值判断,误差相近时选择较小c
       if abs(error - min_error) <= eps && bestc > ci 
          min_error = error;
          bestc = ci;
          bestg = gi;
       end
    end
end

cmd = [' -c ',num2str(bestc),' -g ',num2str(bestg),' -s 3 -p 0.01'];
svr_model = svmtrain(output_train, input_train, cmd);

[Predict1] = svmpredict(output_train, input_train, svr_model);
predict1 = mapminmax('reverse', Predict1, ps2);

[Predict2] = svmpredict(output_test, input_test, svr_model);
predict2 = mapminmax('reverse', Predict2, ps2);

%% GA参数初始化
iter_num = 100; % 迭代次数
group_num = 20; % 种群规模
cross_rate = 0.5;
mutation_rate = 0.1;

% SVR
num = 10;

% 染色体长度
lenchrom = ones(1, 2);

% 参数范围（C、gamma）
limit = [-5 * ones(2, 1) 5 * ones(2, 1)];

% 初始化种群
for i = 1:group_num
    initial = rand(1, length(lenchrom));  % 产生0-1的随机数
    initial_chrom(i,:) = limit(:,1)' + (limit(:,2) - limit(:,1))'.* initial; % 变成一行染色体的形式
    fitness(i) = fitness1(output_train, input_train, initial_chrom(i,1), initial_chrom(i,2), num);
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
        new_fitness(j) = fitness1(output_train, input_train, new_chrom(j,1),new_chrom(j,2), num);
        
        % 个体最优更新
        if local_fitness(j) > new_fitness(j)
            local_fitness(j) = new_fitness(j);
            local_chrom(j,:) = new_chrom(j,:);
        end
        
        % 群体最优更新
        if global_fitness > new_fitness(j)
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

%% PSO-SVR模型训练/预测
cmd = ['-c ', num2str(num^best_params_GA(1)), ' -g ', num2str(num^best_params_GA(2)),...
    ' -s 3 -p 0.01'];
GA_svr_model = svmtrain(output_train, input_train, cmd);

[Predict1_GA] = svmpredict(output_train, input_train, GA_svr_model);
predict1_GA = mapminmax('reverse', Predict1_GA, ps2);

[Predict2_GA] = svmpredict(output_test, input_test, GA_svr_model);
predict2_GA = mapminmax('reverse', Predict2_GA, ps2);

%% 打印最优参数
disp('网格搜索最优参数');
str = sprintf( 'Best c = %g Best g = %g',...
    bestc, bestg);
disp(str);

disp('PSO优化最优参数');
str = sprintf( 'Best c = %g Best g = %g',...
    num^best_params_GA(1), num^best_params_GA(2));
disp(str);

%% 计算预测误差
mse_train = mean((out_train - predict1).^2);
rmse_train = sqrt(mean((out_train - predict1).^2));
mae_train = mean(abs(out_train - predict1));
mre_train = mean(abs((out_train - predict1)./ out_train));
corr_train = corrcoef(out_train, predict1);
r_train = corr_train(1, 2);

mse_GA_train = mean((out_train - predict1_GA).^2);
rmse_GA_train = sqrt(mean((out_train - predict1_GA).^2));
mae_GA_train = mean(abs(out_train - predict1_GA));
mre_GA_train = mean(abs((out_train - predict1_GA)./ out_train));
corr_GA_train = corrcoef(out_train, predict1_GA);
r_GA_train = corr_GA_train(1, 2);

mse_test = mean((out_test - predict2).^2);
rmse_test = sqrt(mean((out_test - predict2).^2));
mae_test = mean(abs(out_test - predict2));
mre_test = mean(abs((out_test - predict2)./ out_test));
corr_test = corrcoef(out_test, predict2);
r_test = corr_test(1, 2);

mse_GA_test = mean((out_test - predict2_GA).^2);
rmse_GA_test = sqrt(mean((out_test - predict2_GA).^2));
mae_GA_test = mean(abs(out_test - predict2_GA));
mre_GA_test = mean(abs((out_test - predict2_GA)./ out_test));
corr_GA_test = corrcoef(out_test, predict2_GA);
r_GA_test = corr_GA_test(1, 2);

%% 结果可视化
% 适应度曲线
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
plot(1:length(out_train), predict1_GA, '-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','Gaussian Kernel','GA-SVR');
xlabel('Sample Numbers');
ylabel('Yarn Coefficient of Variation');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

% 测试集预测结果对比
figure;
plot(1:length(out_test), out_test,'-.*', 'LineWidth', 1.2);
hold on;
plot(1:length(out_test), predict2,'-', 'LineWidth', 1.2);
plot(1:length(out_test), predict2_GA,'-', 'LineWidth', 1.2);
grid on;
legend('Actual Values','Gaussian Kernel','GA-SVR');
xlabel('Sample Numbers');
ylabel('Yarn Coefficient of Variation');
box on; % 显示所有边框
set(gca,'box','off'); % 关闭图形区域边框
grid off; % 去掉背景网格线
axis normal;

%% 定义fitness1函数
function error = fitness1(output_train, input_train, c, g, bestnum)
cmd = [' -c ',num2str( bestnum^c ),' -g ',num2str( bestnum^g ),' -s 3 -p 0.1'];
model = svmtrain(output_train, input_train, cmd);
[Predict] = svmpredict(output_train, input_train, model);
error = sqrt(mean((Predict - output_train).^2));
end
