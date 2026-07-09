# Comprehensive-Credit-Risk-Simulation-with-PD-EAD-LGD-and-ECL-using-python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, lognorm, beta, bernoulli
from scipy.optimize import minimize
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


# CREDIT RISK SIMULATION WITH PD, EAD, LGD, AND ECL


class CreditRiskECLSimulator:
    """
    Comprehensive Credit Risk Simulation incorporating:
    - PD (Probability of Default)
    - EAD (Exposure at Default)
    - LGD (Loss Given Default)
    - ECL (Expected Credit Loss)
    
    Based on IFRS 9 and Basel III frameworks
    """
    
    def __init__(self, 
                 n_borrowers=1000,
                 n_simulations=10000,
                 time_horizon=1,  # years
                 risk_free_rate=0.03,
                 economic_scenarios=['baseline', 'adverse', 'severe']):
        """
        Initialize Credit Risk Simulation Parameters
        
        Parameters:
        -----------
        n_borrowers : int
            Number of borrowers in portfolio
        n_simulations : int
            Number of Monte Carlo simulations
        time_horizon : float
            Time horizon in years (1-year for IFRS 9 Stage 1 & 2)
        risk_free_rate : float
            Risk-free rate for discounting
        economic_scenarios : list
            Economic scenarios for stress testing
        """
        self.n_borrowers = n_borrowers
        self.n_simulations = n_simulations
        self.time_horizon = time_horizon
        self.risk_free_rate = risk_free_rate
        self.economic_scenarios = economic_scenarios
        
        # Results storage
        self.results = {}
        self.portfolio_metrics = {}
        self.borrower_data = None
        
        # Set random seed for reproducibility
        np.random.seed(42)
        
    def generate_borrower_portfolio(self):
        """
        Generate realistic borrower portfolio with PD, EAD, and LGD parameters
        """
        print(" Generating Borrower Portfolio...")
        
        # 1. Exposure at Default (EAD) - lognormal distribution
        # EAD typically ranges from small loans to large corporate exposures
        ead_params = {
            'mean': np.log(1_000_000),  # Average exposure of $1M
            'sigma': 1.5                # High variability
        }
        self.ead = np.random.lognormal(
            mean=ead_params['mean'],
            sigma=ead_params['sigma'],
            size=self.n_borrowers
        )
        
        # 2. Probability of Default (PD) - mixture distribution
        # PDs typically range from 0.01% to 20%+
        # Using a mixture of Beta distributions for realistic PD distribution
        
        # Different segments: Low, Medium, High risk
        segment_weights = [0.60, 0.30, 0.10]  # 60% low risk, 30% medium, 10% high
        segment_pd_params = [
            {'alpha': 2, 'beta': 98, 'scale': 0.02},    # Low risk (PD ~0-2%)
            {'alpha': 5, 'beta': 45, 'scale': 0.08},    # Medium risk (PD ~0-8%)
            {'alpha': 3, 'beta': 10, 'scale': 0.25}     # High risk (PD ~0-25%)
        ]
        
        self.pd = np.zeros(self.n_borrowers)
        self.credit_rating = np.zeros(self.n_borrowers, dtype=object)
        self.segment = np.zeros(self.n_borrowers, dtype=int)
        
        # Assign segments
        for i in range(self.n_borrowers):
            segment = np.random.choice([0, 1, 2], p=segment_weights)
            self.segment[i] = segment
            params = segment_pd_params[segment]
            # Scale beta distribution to appropriate PD range
            self.pd[i] = beta.rvs(params['alpha'], params['beta']) * params['scale']
            
            # Assign credit rating based on PD
            if self.pd[i] < 0.005:
                self.credit_rating[i] = 'AAA'
            elif self.pd[i] < 0.01:
                self.credit_rating[i] = 'AA'
            elif self.pd[i] < 0.02:
                self.credit_rating[i] = 'A'
            elif self.pd[i] < 0.05:
                self.credit_rating[i] = 'BBB'
            elif self.pd[i] < 0.10:
                self.credit_rating[i] = 'BB'
            elif self.pd[i] < 0.15:
                self.credit_rating[i] = 'B'
            else:
                self.credit_rating[i] = 'CCC'
        
        # 3. Loss Given Default (LGD) - beta distribution
        # LGD typically ranges from 0% to 100%
        # Recovery rates vary by collateral and seniority
        self.lgd = np.zeros(self.n_borrowers)
        
        # Different LGD distributions by collateral type
        collateral_types = ['Secured', 'Unsecured', 'Subordinated']
        collateral_weights = [0.45, 0.40, 0.15]  # 45% secured, 40% unsecured, 15% subordinated
        
        lgd_params = {
            'Secured': {'alpha': 3, 'beta': 8, 'scale': 0.70},      # LGD ~10-70%
            'Unsecured': {'alpha': 4, 'beta': 6, 'scale': 0.80},    # LGD ~20-80%
            'Subordinated': {'alpha': 2, 'beta': 3, 'scale': 0.95}  # LGD ~40-95%
        }
        
        self.collateral_type = np.zeros(self.n_borrowers, dtype=object)
        for i in range(self.n_borrowers):
            coll_type = np.random.choice(collateral_types, p=collateral_weights)
            self.collateral_type[i] = coll_type
            params = lgd_params[coll_type]
            self.lgd[i] = beta.rvs(params['alpha'], params['beta']) * params['scale']
            # Ensure LGD is between 0 and 1
            self.lgd[i] = np.clip(self.lgd[i], 0.01, 0.99)
        
        # 4. Correlation between PD and LGD (negative correlation)
        # Higher PD borrowers often have lower recovery rates
        correlation_pd_lgd = -0.3
        random_factor = np.random.normal(0, 1, self.n_borrowers)
        # Adjust LGD based on PD to create correlation
        self.lgd = self.lgd + correlation_pd_lgd * (self.pd - np.mean(self.pd))
        self.lgd = np.clip(self.lgd, 0.01, 0.99)
        
        # 5. Maturity and tenor
        self.maturity = np.random.uniform(1, 10, self.n_borrowers)  # 1-10 years
        
        # 6. Industry sector
        industries = ['Financial', 'Technology', 'Healthcare', 'Energy', 'Consumer', 
                     'Industrial', 'Real Estate', 'Utilities', 'Materials', 'Telecom']
        self.industry = np.random.choice(industries, self.n_borrowers)
        
        # 7. Macroeconomic factors (for stress testing)
        self.macro_factor = np.random.normal(0, 1, self.n_borrowers)
        
        # Store borrower data
        self.borrower_data = pd.DataFrame({
            'Borrower_ID': np.arange(1, self.n_borrowers + 1),
            'EAD': self.ead,
            'PD': self.pd,
            'LGD': self.lgd,
            'Credit_Rating': self.credit_rating,
            'Collateral_Type': self.collateral_type,
            'Industry': self.industry,
            'Maturity': self.maturity,
            'Segment': self.segment,
            'Macro_Factor': self.macro_factor
        })
        
        print(f"   Total Exposure: ${np.sum(self.ead):,.2f}")
        print(f"   Average PD: {np.mean(self.pd):.4%}")
        print(f"   Average LGD: {np.mean(self.lgd):.4%}")
        print(f"   Rating Distribution:")
        for rating in ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC']:
            count = np.sum(self.credit_rating == rating)
            print(f"      {rating}: {count:4d} ({count/self.n_borrowers:.1%})")
        
        return self.borrower_data
    
    def calculate_expected_loss_single(self, pd, ead, lgd):
        """
        Calculate Expected Credit Loss (ECL) for a single exposure
        
        ECL = PD × EAD × LGD
        """
        return pd * ead * lgd
    
    def simulate_defaults_merton(self):
        """
        Simulate defaults using Merton model with systematic and idiosyncratic risk
        """
        print(f" Running {self.n_simulations:,} Monte Carlo simulations...")
        
        # Initialize arrays
        self.default_indicators = np.zeros((self.n_simulations, self.n_borrowers))
        self.losses = np.zeros((self.n_simulations, self.n_borrowers))
        self.ecl_simulations = np.zeros(self.n_simulations)
        self.default_counts = np.zeros(self.n_simulations)
        
        # Systematic factor (common economic shock)
        systematic_shock = np.random.normal(0, 1, self.n_simulations)
        
        # Correlation parameters (systematic risk component)
        correlation = 0.20  # 20% systematic risk
        
        for sim in range(self.n_simulations):
            # Idiosyncratic shocks for each borrower
            idiosyncratic_shock = np.random.normal(0, 1, self.n_borrowers)
            
            # Asset value model: Z_i = √ρ * M + √(1-ρ) * ε_i
            z_scores = (np.sqrt(correlation) * systematic_shock[sim] + 
                       np.sqrt(1 - correlation) * idiosyncratic_shock)
            
            # Default threshold based on PD
            threshold = norm.ppf(self.pd)
            
            # Default if z-score falls below threshold
            defaults = z_scores < threshold
            self.default_indicators[sim, :] = defaults
            
            # Calculate losses
            loss = self.ead * self.lgd * defaults
            self.losses[sim, :] = loss
            
            # Calculate ECL for this simulation
            self.ecl_simulations[sim] = np.sum(loss)
            
            # Count defaults
            self.default_counts[sim] = np.sum(defaults)
        
        return self
    
    def calculate_expected_credit_loss(self):
        """
        Calculate Expected Credit Loss (ECL) and related metrics
        """
        print(" Calculating Expected Credit Loss...")
        
        # 1. Individual expected losses
        self.individual_ecl = self.pd * self.ead * self.lgd
        self.borrower_data['Individual_ECL'] = self.individual_ecl
        
        # 2. Portfolio Expected Loss
        self.portfolio_ecl = np.sum(self.individual_ecl)
        
        # 3. Unexpected Loss (UL) - Standard deviation of loss
        self.unexpected_loss = np.std(self.ecl_simulations)
        
        # 4. Value at Risk (VaR) and Expected Shortfall (ES)
        self.var_95 = np.percentile(self.ecl_simulations, 95)
        self.var_99 = np.percentile(self.ecl_simulations, 99)
        self.var_999 = np.percentile(self.ecl_simulations, 99.9)
        
        self.es_95 = np.mean(self.ecl_simulations[self.ecl_simulations >= self.var_95])
        self.es_99 = np.mean(self.ecl_simulations[self.ecl_simulations >= self.var_99])
        self.es_999 = np.mean(self.ecl_simulations[self.ecl_simulations >= self.var_999])
        
        # 5. Expected default rate
        self.expected_default_rate = np.mean(self.default_counts) / self.n_borrowers
        
        # 6. Loss distribution moments
        self.loss_mean = np.mean(self.ecl_simulations)
        self.loss_std = np.std(self.ecl_simulations)
        self.loss_skewness = pd.Series(self.ecl_simulations).skew()
        self.loss_kurtosis = pd.Series(self.ecl_simulations).kurtosis()
        
        # 7. Loss given default distribution
        self.lgd_mean = np.mean(self.lgd)
        self.lgd_std = np.std(self.lgd)
        
        # 8. Concentration risk (Herfindahl-Hirschman Index)
        exposure_weights = self.ead / np.sum(self.ead)
        self.hhi = np.sum(exposure_weights ** 2)
        
        # 9. Economic capital (99.9% VaR)
        self.economic_capital = self.var_999 - self.portfolio_ecl
        
        # 10. Risk-adjusted return metrics
        self.expected_return = 0.05  # Assumed
        self.risk_adjusted_return = (self.expected_return - self.portfolio_ecl) / self.economic_capital
        
        # Store all metrics
        self.portfolio_metrics = {
            'portfolio_ecl': self.portfolio_ecl,
            'unexpected_loss': self.unexpected_loss,
            'var_95': self.var_95,
            'var_99': self.var_99,
            'var_999': self.var_999,
            'es_95': self.es_95,
            'es_99': self.es_99,
            'es_999': self.es_999,
            'expected_default_rate': self.expected_default_rate,
            'loss_mean': self.loss_mean,
            'loss_std': self.loss_std,
            'loss_skewness': self.loss_skewness,
            'loss_kurtosis': self.loss_kurtosis,
            'lgd_mean': self.lgd_mean,
            'lgd_std': self.lgd_std,
            'hhi': self.hhi,
            'economic_capital': self.economic_capital,
            'risk_adjusted_return': self.risk_adjusted_return
        }
        
        return self
    
    def stress_test_scenarios(self):
        """
        Perform stress testing under different economic scenarios
        """
        print(" Performing Stress Test Scenarios...")
        
        scenario_results = {}
        
        for scenario in self.economic_scenarios:
            # Scenario adjustments
            if scenario == 'baseline':
                pd_multiplier = 1.0
                lgd_multiplier = 1.0
                ead_multiplier = 1.0
                correlation_multiplier = 1.0
            elif scenario == 'adverse':
                pd_multiplier = 1.5   # 50% increase in PD
                lgd_multiplier = 1.2   # 20% increase in LGD
                ead_multiplier = 1.1   # 10% increase in EAD
                correlation_multiplier = 1.3  # 30% increase in correlation
            elif scenario == 'severe':
                pd_multiplier = 2.5   # 150% increase in PD
                lgd_multiplier = 1.5   # 50% increase in LGD
                ead_multiplier = 1.2   # 20% increase in EAD
                correlation_multiplier = 2.0  # 100% increase in correlation
            else:
                continue
            
            # Apply scenario adjustments
            adjusted_pd = np.clip(self.pd * pd_multiplier, 0, 1)
            adjusted_lgd = np.clip(self.lgd * lgd_multiplier, 0.01, 0.99)
            adjusted_ead = self.ead * ead_multiplier
            
            # Calculate scenario ECL
            scenario_ecl = np.sum(adjusted_pd * adjusted_ead * adjusted_lgd)
            
            # Run quick simulation for scenario VaR
            correlation = 0.20 * correlation_multiplier
            systematic_shock = np.random.normal(0, 1, self.n_simulations // 10)
            scenario_losses = []
            
            for shock in systematic_shock[:1000]:  # Reduced simulations for speed
                idiosyncratic = np.random.normal(0, 1, self.n_borrowers)
                z_scores = (np.sqrt(correlation) * shock + 
                           np.sqrt(1 - correlation) * idiosyncratic)
                threshold = norm.ppf(adjusted_pd)
                defaults = z_scores < threshold
                loss = np.sum(adjusted_ead * adjusted_lgd * defaults)
                scenario_losses.append(loss)
            
            scenario_results[scenario] = {
                'ecl': scenario_ecl,
                'var_99': np.percentile(scenario_losses, 99),
                'expected_default_rate': np.mean(adjusted_pd),
                'avg_lgd': np.mean(adjusted_lgd),
                'total_exposure': np.sum(adjusted_ead)
            }
        
        self.scenario_results = scenario_results
        return self
    
    def calculate_by_rating(self):
        """
        Calculate ECL by rating class
        """
        rating_ecl = {}
        for rating in ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC']:
            mask = self.credit_rating == rating
            if np.sum(mask) > 0:
                rating_ecl[rating] = {
                    'count': np.sum(mask),
                    'total_exposure': np.sum(self.ead[mask]),
                    'avg_pd': np.mean(self.pd[mask]),
                    'avg_lgd': np.mean(self.lgd[mask]),
                    'ecl': np.sum(self.individual_ecl[mask])
                }
        
        self.rating_ecl = rating_ecl
        return self
    
    def run_simulation(self):
        """
        Run complete credit risk simulation
        """
        print("\n" + "="*70)
        print("🏦 CREDIT RISK SIMULATION WITH PD, EAD, LGD, AND ECL")
        print("="*70)
        
        self.generate_borrower_portfolio()
        self.simulate_defaults_merton()
        self.calculate_expected_credit_loss()
        self.stress_test_scenarios()
        self.calculate_by_rating()
        
        return self
    
    def plot_results(self):
        """
        Create comprehensive visualizations
        """
        fig = plt.figure(figsize=(18, 14))
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        # 1. PD Distribution
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.hist(self.pd * 100, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        ax1.axvline(np.mean(self.pd) * 100, color='red', linestyle='--', 
                   label=f'Mean: {np.mean(self.pd):.2%}')
        ax1.set_xlabel('PD (%)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Probability of Default (PD) Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. LGD Distribution
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.hist(self.lgd * 100, bins=50, alpha=0.7, color='coral', edgecolor='black')
        ax2.axvline(np.mean(self.lgd) * 100, color='red', linestyle='--', 
                   label=f'Mean: {np.mean(self.lgd):.2%}')
        ax2.set_xlabel('LGD (%)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Loss Given Default (LGD) Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. EAD Distribution
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(self.ead / 1_000_000, bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
        ax3.axvline(np.mean(self.ead) / 1_000_000, color='red', linestyle='--', 
                   label=f'Mean: ${np.mean(self.ead)/1_000_000:,.0f}M')
        ax3.set_xlabel('EAD ($ millions)')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Exposure at Default (EAD) Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. PD vs LGD Relationship
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.scatter(self.pd * 100, self.lgd * 100, alpha=0.3, s=10)
        ax4.set_xlabel('PD (%)')
        ax4.set_ylabel('LGD (%)')
        ax4.set_title('PD vs LGD Relationship')
        ax4.grid(True, alpha=0.3)
        
        # 5. Loss Distribution
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.hist(self.ecl_simulations / 1_000_000, bins=50, alpha=0.7, color='purple', edgecolor='black')
        ax5.axvline(self.portfolio_ecl / 1_000_000, color='green', linewidth=2, 
                   label=f'Expected Loss: ${self.portfolio_ecl/1_000_000:,.0f}M')
        ax5.axvline(self.var_95 / 1_000_000, color='orange', linestyle='--', 
                   label=f'VaR 95%: ${self.var_95/1_000_000:,.0f}M')
        ax5.axvline(self.var_99 / 1_000_000, color='red', linestyle='--', 
                   label=f'VaR 99%: ${self.var_99/1_000_000:,.0f}M')
        ax5.set_xlabel('Portfolio Loss ($ millions)')
        ax5.set_ylabel('Frequency')
        ax5.set_title('Portfolio Loss Distribution')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. ECL by Rating
        ax6 = fig.add_subplot(gs[1, 2])
        ratings = list(self.rating_ecl.keys())
        ecl_values = [self.rating_ecl[r]['ecl'] / 1_000_000 for r in ratings]
        ax6.bar(ratings, ecl_values, color='darkblue', alpha=0.7)
        ax6.set_xlabel('Credit Rating')
        ax6.set_ylabel('ECL ($ millions)')
        ax6.set_title('Expected Credit Loss by Rating')
        ax6.grid(True, alpha=0.3)
        
        # 7. Stress Test Scenarios
        ax7 = fig.add_subplot(gs[2, 0])
        scenarios = list(self.scenario_results.keys())
        ecl_stress = [self.scenario_results[s]['ecl'] / 1_000_000 for s in scenarios]
        var_stress = [self.scenario_results[s]['var_99'] / 1_000_000 for s in scenarios]
        x = np.arange(len(scenarios))
        width = 0.35
        ax7.bar(x - width/2, ecl_stress, width, label='ECL', alpha=0.7)
        ax7.bar(x + width/2, var_stress, width, label='VaR 99%', alpha=0.7)
        ax7.set_xlabel('Scenario')
        ax7.set_ylabel('Loss ($ millions)')
        ax7.set_title('Stress Test Results')
        ax7.set_xticks(x)
        ax7.set_xticklabels(scenarios)
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # 8. Cumulative Loss Distribution
        ax8 = fig.add_subplot(gs[2, 1])
        sorted_losses = np.sort(self.ecl_simulations / 1_000_000)
        cumulative_prob = np.arange(1, len(sorted_losses) + 1) / len(sorted_losses)
        ax8.plot(sorted_losses, cumulative_prob, linewidth=2, color='darkgreen')
        ax8.axvline(self.var_99 / 1_000_000, color='red', linestyle='--', 
                   label=f'VaR 99%: ${self.var_99/1_000_000:,.0f}M')
        ax8.set_xlabel('Portfolio Loss ($ millions)')
        ax8.set_ylabel('Cumulative Probability')
        ax8.set_title('Cumulative Loss Distribution')
        ax8.legend()
        ax8.grid(True, alpha=0.3)
        
        # 9. Default Rate vs ECL
        ax9 = fig.add_subplot(gs[2, 2])
        default_rate_by_sim = self.default_counts / self.n_borrowers
        ax9.scatter(default_rate_by_sim * 100, self.ecl_simulations / 1_000_000, 
                   alpha=0.3, s=5)
        ax9.set_xlabel('Default Rate (%)')
        ax9.set_ylabel('ECL ($ millions)')
        ax9.set_title('Default Rate vs Expected Credit Loss')
        ax9.grid(True, alpha=0.3)
        
        # 10. Risk Metrics Summary
        ax10 = fig.add_subplot(gs[3, :])
        ax10.axis('off')
        
        metrics_text = f"""
        {'='*80}
        CREDIT RISK METRICS SUMMARY
        {'='*80}
        
        PORTFOLIO COMPOSITION:
        Total Borrowers: {self.n_borrowers:,}
        Total Exposure: ${np.sum(self.ead):,.2f}
        Average PD: {np.mean(self.pd):.4%}
        Average LGD: {np.mean(self.lgd):.4%}
        Concentration (HHI): {self.hhi:.4f}
        
        EXPECTED CREDIT LOSS (ECL):
        Portfolio ECL: ${self.portfolio_ecl:,.2f}
        ECL as % of Exposure: {self.portfolio_ecl/np.sum(self.ead):.4%}
        Unexpected Loss: ${self.unexpected_loss:,.2f}
        
        RISK METRICS:
        VaR 95%: ${self.var_95:,.2f}
        VaR 99%: ${self.var_99:,.2f}
        VaR 99.9%: ${self.var_999:,.2f}
        Expected Shortfall 99%: ${self.es_99:,.2f}
        Economic Capital: ${self.economic_capital:,.2f}
        
        LOSS DISTRIBUTION:
        Mean Loss: ${self.loss_mean:,.2f}
        Std Dev: ${self.loss_std:,.2f}
        Skewness: {self.loss_skewness:.4f}
        Kurtosis: {self.loss_kurtosis:.4f}
        
        STRESS TEST (ECL):
        Baseline: ${self.scenario_results['baseline']['ecl']/1_000_000:,.2f}M
        Adverse: ${self.scenario_results['adverse']['ecl']/1_000_000:,.2f}M
        Severe: ${self.scenario_results['severe']['ecl']/1_000_000:,.2f}M
        {'='*80}
        """
        
        ax10.text(0.1, 0.9, metrics_text, transform=ax10.transAxes, 
                 fontsize=10, verticalalignment='top', family='monospace')
        
        plt.tight_layout()
        plt.show()
    
    def print_summary(self):
        """
        Print comprehensive summary
        """
        print("\n" + "="*80)
        print(" EXPECTED CREDIT LOSS (ECL) SIMULATION SUMMARY")
        print("="*80)
        
        print("\n PORTFOLIO COMPOSITION:")
        print(f"   Total Borrowers: {self.n_borrowers:,}")
        print(f"   Total Exposure: ${np.sum(self.ead):,.2f}")
        print(f"   Average Exposure: ${np.mean(self.ead):,.2f}")
        print(f"   Average PD: {np.mean(self.pd):.4%}")
        print(f"   Average LGD: {np.mean(self.lgd):.4%}")
        print(f"   Concentration (HHI): {self.hhi:.4f}")
        
        print("\n EXPECTED CREDIT LOSS (ECL):")
        print(f"   Portfolio ECL: ${self.portfolio_ecl:,.2f}")
        print(f"   ECL as % of Exposure: {self.portfolio_ecl/np.sum(self.ead):.4%}")
        print(f"   Unexpected Loss: ${self.unexpected_loss:,.2f}")
        print(f"   Expected Default Rate: {self.expected_default_rate:.4%}")
        
        print("\n VALUE AT RISK & ECONOMIC CAPITAL:")
        print(f"   VaR 95%: ${self.var_95:,.2f}")
        print(f"   VaR 99%: ${self.var_99:,.2f}")
        print(f"   VaR 99.9%: ${self.var_999:,.2f}")
        print(f"   Expected Shortfall 99%: ${self.es_99:,.2f}")
        print(f"   Economic Capital: ${self.economic_capital:,.2f}")
        
        print("\n LOSS DISTRIBUTION:")
        print(f"   Mean Loss: ${self.loss_mean:,.2f}")
        print(f"   Std Dev: ${self.loss_std:,.2f}")
        print(f"   Skewness: {self.loss_skewness:.4f}")
        print(f"   Kurtosis: {self.loss_kurtosis:.4f}")
        
        print("\n🔬 STRESS TEST RESULTS:")
        for scenario, results in self.scenario_results.items():
            print(f"\n   {scenario.upper()} SCENARIO:")
            print(f"      ECL: ${results['ecl']/1_000_000:,.2f}M")
            print(f"      VaR 99%: ${results['var_99']/1_000_000:,.2f}M")
            print(f"      Expected Default Rate: {results['expected_default_rate']:.4%}")
            print(f"      Avg LGD: {results['avg_lgd']:.4%}")
        
        print("\n ECL BY RATING:")
        for rating, data in self.rating_ecl.items():
            print(f"   {rating}: {data['count']:4d} borrowers, ECL: ${data['ecl']/1_000_000:,.2f}M, Avg PD: {data['avg_pd']:.4%}")
        
        print("\n" + "="*80)
        print(" SIMULATION COMPLETE")
        print("="*80)
    
    def export_to_excel(self, filename="credit_risk_results.xlsx"):
        """
        Export results to Excel
        """
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # Borrower data
            self.borrower_data.to_excel(writer, sheet_name='Borrower_Data', index=False)
            
            # Portfolio metrics
            metrics_df = pd.DataFrame([self.portfolio_metrics])
            metrics_df.to_excel(writer, sheet_name='Portfolio_Metrics', index=False)
            
            # Stress test results
            stress_df = pd.DataFrame(self.scenario_results).T
            stress_df.to_excel(writer, sheet_name='Stress_Test')
            
            # Rating ECL
            rating_df = pd.DataFrame(self.rating_ecl).T
            rating_df.to_excel(writer, sheet_name='Rating_ECL')
            
            # Loss distribution
            loss_dist = pd.DataFrame({
                'Simulation_Loss': self.ecl_simulations,
                'Default_Count': self.default_counts
            })
            loss_dist.to_excel(writer, sheet_name='Loss_Distribution', index=False)
        
        print(f"\n Results exported to '{filename}'")


# MAIN EXECUTION


if __name__ == "__main__":
    # Initialize simulator
    simulator = CreditRiskECLSimulator(
        n_borrowers=2000,
        n_simulations=10000,
        time_horizon=1,
        risk_free_rate=0.03,
        economic_scenarios=['baseline', 'adverse', 'severe']
    )
    
    # Run simulation
    simulator.run_simulation()
    
    # Print summary
    simulator.print_summary()
    
    # Create plots
    simulator.plot_results()
    
    # Export results (optional)
    # simulator.export_to_excel("credit_risk_analysis.xlsx")
    
    print("\n KEY INSIGHTS:")
    print(f"   • Expected Credit Loss (ECL): ${simulator.portfolio_ecl:,.2f}")
    print(f"   • Economic Capital Required: ${simulator.economic_capital:,.2f}")
    print(f"   • Loss Given Default (Avg): {simulator.lgd_mean:.2%}")
    print(f"   • Probability of Default (Avg): {np.mean(simulator.pd):.2%}")
    print(f"   • Default Rate (Expected): {simulator.expected_default_rate:.2%}")
    
    # Calculate capital adequacy
    capital_adequacy = simulator.economic_capital / np.sum(simulator.ead)
    print(f"   • Capital Adequacy Ratio: {capital_adequacy:.2%}")
