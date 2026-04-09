# ADAM Agent for ABACUS

ABACUS 的 ADAM 智能体（即ABACUS智能体）是一款以“实现自然语言驱动下AI自主开展材料计算模拟研究实践，推进材料计算模拟的智能化与自动化，与ABACUS开源社区共同成长”为理念，以国产开源第一性原理软件 [ABACUS](http://abacus.ustc.edu.cn/) 为核心计算引擎，以国产开源电子结构计算模块 [PyATB](https://github.com/pyatb/pyatb)、ABACUS 开源智能体工具仓库 [ABACUS-agent-tools](https://github.com/deepmodeling/ABACUS-agent-tools/tree/develop) 以及其他科学计算 Python 包为依赖库的，基于 ATP 协议开发的科学计算 AI 智能体。

以下是 ABACUS 智能体的使用文档，可以帮助你更好的使用ABACUS完成计算任务。

# ABACUS简介

**ABACUS（Atomic-orbital Based Ab-initio Computation at UStc. 中文名：原子算筹）** 是一款 **国产开源** 的以 DFT 计算为主的第一性原理软件，由中国科学技术大学何力新教授、中科院物理研究所任新国研究员和北京大学陈默涵研究员主导开发，拥有完全自主知识产权。其主要开发人员来自中国科学技术大学、中国科学院物理研究所、北京大学、北京科学智能研究院和合肥综合性国家科学中心人工智能研究院等单位。

ABACUS 专注于凝聚态材料的模拟计算，其可通过求解 Kohn-Sham 方程来获得材料基态的电荷密度分布，进而计算目标材料的各项物理性质。该软件包支持利用平面波基组或数值原子轨道基组开展计算，支持 LDA、GGA、meta-GGA 和杂化泛函且能通过 RI 方法显著加速杂化泛函计算。

2024年，ABACUS 持续迭代升级，先后推出 3.8、3.9 版本及首个长期支持版本 3.10-LTS，伴随系列小版本更新，其稳定性与计算效率实现显著跃升。目前，围绕 ABACUS 软件已经形成了一个完整的材料性质计算平台，涵盖了声、光、电、磁等多种物理性质的计算。更重要的是，平台新增多个核心模块，不仅拓展了对 GPU、DCU 等新型硬件的适配能力，更引入了多种前沿电子结构算法，为材料计算提供了更多的方法论支撑。

未来，ABACUS将继续秉持开源、协作、AI驱动的理念，推动电子结构计算方法的持续演进，成为连接量子精度与AI效率的桥梁，为全球材料与分子模拟研究提供坚实支撑。

# ABACUS重要参考资料

- [ABACUS官网](http://abacus.ustc.edu.cn/)
- [ABACUS官方文档](https://abacus.deepmodeling.com/en/stable/index.html)
- [ABACUS中文文档](https://mcresearch.github.io/abacus-user-guide/)
- [ABACUS GitHub Repository](https://github.com/deepmodeling/abacus-develop)
- [ABACUS Gitee Repository](https://gitee.com/deepmodeling/abacus-develop)

# ABACUS相关科研进展

此处中文版本为原子算筹公众号链接，英文版本为论文链接。

- [国产开源第一性原理软件里程碑！30家单位联合发表ABACUS软件综述，聚焦AI赋能的电子结构计算(JCP文章)](https://mp.weixin.qq.com/s/F6cukdR_BHPwCCbWxbuUfw)
- [北京大学陈默涵团队--发展AI密度泛函为表面CO吸附难题提供兼顾精度和效率的新方法(AI Sci. 文章)](https://mp.weixin.qq.com/s/LTUGWSOkUoHcsQBgfyshZw)
- [对称性支配下偶极子随机跃迁诱导的巨压电效应——西湖大学刘仕团队发表最新成果(PRL文章)](https://mp.weixin.qq.com/s/coOXrCHse9O_49z6f25DhQ)
- [中科大团队在铁电研究领域取得重要突破 ，提出广义 Neumann 定理，有望改写铁电研究的教科书(PRL文章)](https://mp.weixin.qq.com/s/Q4vkbHxLwqbSm7e9Tg6vjA)
- [应变调控交错磁体磁序新机制揭示 --CrSb薄膜中实现自旋简并态(AM文章)](https://mp.weixin.qq.com/s/XOzY3O8JLzCx2nyhOjnS8w)
- [ABACUS 相关的全部文章一览](http://www2.coe.pku.edu.cn/subpaget.asp?id=764)

# 目前支持的计算功能

## 结构建模

1. 支持使用用户上传的结构文件执行计算任务，支持的结构格式包括CIF，VASP/POSCAR，ABACUS/STRU等
2. 支持从Materials Project晶体数据库中检索并下载晶体结构
3. 支持基于科学计算Python库的晶体/分子/分子晶体等结构从头构建
4. 支持基于科学计算Python库的表面/表面吸附/异质结等结构构建，并支持识别不同的表面吸附位点。

## 输入准备

1. 自主识别用于开展 ABACUS 计算的结构类型和特点，并根据识别结果推荐合适的 ABACUS 计算参数。 
2. 基于目标结构，推荐的 ABACUS 计算参数和用户要求，准备 ABACUS 计算输入文件，包括输入文件 INPUT，结构文件 STRU，各元素推荐的赝势和轨道文件等。

## 性质计算与结果分析

1. 单点能计算(SCF)：计算能量、原子受力，晶格应力
2. 结构优化计算：包括原子结构优化和晶格结构优化，以获取体系最优结构。
3. 分子动力学模拟：支持NVE、NVT、NPT、Langevin等系综
4. 电子结构计算：能带结构、态密度(DOS)(包括投影态密度(PDOS))
5. 弹性常数计算：计算材料的弹性常数张量和体模量
6. 状态方程(EOS)计算：通过拟合不同体积下的能量，获得材料的状态方程
7. 声子谱计算：计算声子色散关系和态密度
8. 振动分析：计算分子或材料的振动频率和模式，同时进行热力学性质计算。
9. 电子性质计算：包括电子局域函数(ELF)、电荷密度差、自旋密度等电子性质的计算。
10. Bader电荷分析：计算原子的电荷分布。
11. 功函数计算：计算表面的功函数。
12. 空位形成能计算：计算向材料中引入空穴的形成能。
13. 面内外泊松比计算：通过拉伸应变的方法计算二维材料泊松比。
14. 光学性质计算：计算材料的光吸收以及介电函数的实部虚部。
15. 磁性性质计算：计算获得自旋分裂图，对判断材料是否具有自旋相关特征。
各性质计算工具自带计算结果分析和可视化功能，同时会保存计算用的输入文件（INPUT，STRU等）和输出文件（abacus.log, OUT.ABACUS/STRU_ION_D, OUT.ABACUS/STRU_NOW.cif, OUT.ABACUS/running_*.log等）供用户查看和下载。


# 更新日志

- 1.1.15：添加了abacus_possion以及abacus_opt工具，以此计算泊松比、光学性质以及添加磁性计算，同时增强STRU、POSCAR、xyz、CIF的结构识别及预处理。
- 1.1.10：添加了abacus_basic_stru_editor工具，以直接编辑STRU文件fix,mag信息，并增强了结构原子选择工具，为Relax/MD任务添加了绘图展示。
- 1.1.9：添加了TiC-Ni异质结的电荷密度差计算案例。
- 1.1.8：提升知识库调用主动性，结构识别工具强化，更新abacus-agent-tools到0.2.5
- 1.1.7：已有功能完善和思维链增强，不再显式调用晶格轴变换工具。
- 1.1.6: 路径登记和检索完善，前台可视化完善等一系列优化。
- 1.1.5：重构结构建模模块，添加结构文件读取工具，完善结构建模和识别，强化表面吸附结构构建。
- 1.1.4：同步abacus-agent-tools到0.2.4，更新镜像到1.0.4，并更新知识库。
- 1.1.3：进一步的前台呈现优化，bug修复和结构识别增强。
- 1.1.2：完善了Mermaid渲染，完善结构读取功能，添加了氧化钴表面案例。
- 1.1.1：完善了任务列表持续维护机制，增强了结构识别工具，完善与添加了一些案例。
- 1.1.0：重构前台呈现模式和思维链，并放宽弹性常量计算的kspacing。
- 1.0.10: 完善了输入输出路径管理。
- 1.0.9：添加结构识别工具，完善了结构读取，强化了所有工具的输出信息，仔细打磨了智能体工作流。制作功函数、反铁磁性体系等其他计算案例。
- 1.0.8：代码重构并进行后端SIF更新，更多功能支持。
- 1.0.7：代码重构，尝试实现了对ABACUS-agent-tools的敏捷调用并失败。
- 1.0.6：完善杂化泛函计算功能和案例，初步的代码重构，修复了一些bug。
- 1.0.5：加入缺陷建模工具，拆分了表面建模和真空层旋转功能。
- 1.0.4: 同步ABACUS-agent-tools到v0.2.1。完善结构建模功能，添加了大量案例以覆盖已支持的功能场景。
- 1.0.3: 完善工具分级，完善弹性资源调度，完善案例。
- 1.0.2: 完善能带计算和DOS计算功能，规范化了后端ABACUS-agent-tools的调用模式，对工具进行了分级。
- 1.0.1: 加入了基于ASE的简单结构建模，添加了知识库，完善了基础文档。
- 1.1.x：[LTS] 持续维护和新功能添加。
- 1.2.0：[developing] ASE-ABACUS相关功能和过渡态计算加入。
- 1.3.0：[develop] 基于aiida-abacus的智能体工具箱全面优化。
- 1.2.0：[developing] ASE-ABACUS相关功能和过渡态计算加入。
- 1.3.0：[develop] 基于aiida-abacus的智能体工具箱全面优化。
