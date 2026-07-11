"""
Tests for Optimization Engine (Phase 6)

Tests the 9-component utility function, weight personalization,
point valuation, and constraint checking.
"""

import pytest
from credit_optimizer.optimization.optimizer import OptimizationEngine
from credit_optimizer.optimization.models import (
    TransactionContext,
    UserProfile,
    Persona,
)
from credit_optimizer.extraction.models import (
    ExtractedCardFacts,
    EarnRate,
    RedemptionPath,
    Milestone,
    ActiveOffer,
)


@pytest.fixture
def optimization_engine():
    """Create optimization engine instance."""
    return OptimizationEngine()


@pytest.fixture
def sample_transaction():
    """Create sample transaction."""
    return TransactionContext(
        amount_inr=5000.0,
        merchant="Taj Hotels",
        category="travel",
        is_online=True,
    )


@pytest.fixture
def traveler_profile():
    """Create traveler user profile."""
    return UserProfile(
        user_id="user_123",
        persona=Persona.TRAVELER,
        monthly_income_inr=150000.0,
        current_utilization_pct=25.0,
        held_card_ids=["card_1"],
        monthly_spend_by_category={"travel": 25000.0},
        annual_flights=12,
        payment_history_score=0.95,
    )


@pytest.fixture
def sample_card_facts():
    """Create sample card facts."""
    return ExtractedCardFacts(
        card_id="test_card",
        card_name="Test Travel Card",
        card_status="active",
        issuer="Test Bank",
        earn_rates=[
            EarnRate(
                category="travel",
                points_per_100_inr=10.0,
                reward_unit="points",
                loyalty_program=None,
                authority_tier=1,
                effective_date="2024-01-01",
            ),
            EarnRate(
                category="dining",
                points_per_100_inr=5.0,
                reward_unit="points",
                loyalty_program=None,
                authority_tier=1,
                effective_date="2024-01-01",
            ),
        ],
        redemption_paths=[
            RedemptionPath(
                path_id="travel_booking",
                path_description="Travel bookings",
                value_per_point_inr=0.50,
                minimum_points=1000,
                conditions=[],
                effective_date="2024-01-01",
            ),
        ],
        milestones=[
            Milestone(
                threshold_inr=100000,
                benefit_description="10,000 bonus points",
                benefit_value_inr=5000.0,
                benefit_category="bonus_points",
                reset_period="annual",
                effective_date="2024-01-01",
            ),
        ],
        active_offers=[],
        annual_fee_inr=2500.0,
        annual_fee_waiver_condition="Spend ₹3L annually",
        joining_fee_inr=2500.0,
        data_freshness_date="2024-01-01",
        has_recent_update=False,
        source_chunk_ids=["chunk_1"],
    )


class TestUtilityComputation:
    """Test utility computation."""
    
    def test_optimize_returns_recommendations(
        self,
        optimization_engine,
        sample_transaction,
        traveler_profile,
        sample_card_facts,
    ):
        """Test that optimize returns ranked recommendations."""
        recommendations = optimization_engine.optimize(
            transaction=sample_transaction,
            user_profile=traveler_profile,
            candidate_cards=[sample_card_facts],
        )
        
        assert len(recommendations) > 0
        assert recommendations[0].rank == 1
        assert recommendations[0].card_id == "test_card"
    
    def test_utility_breakdown_has_all_components(
        self,
        optimization_engine,
        sample_transaction,
        traveler_profile,
        sample_card_facts,
    ):
        """Test that utility breakdown includes all 9 components."""
        recommendations = optimization_engine.optimize(
            transaction=sample_transaction,
            user_profile=traveler_profile,
            candidate_cards=[sample_card_facts],
        )
        
        breakdown = recommendations[0].utility_score.breakdown
        
        # Check all components exist
        assert hasattr(breakdown, 'R_immediate_reward')
        assert hasattr(breakdown, 'M_milestone_progression')
        assert hasattr(breakdown, 'L_liquidity_preservation')
        assert hasattr(breakdown, 'F_future_redemption')
        assert hasattr(breakdown, 'O_offer_stacking')
        assert hasattr(breakdown, 'P_psychological_comfort')
        assert hasattr(breakdown, 'D_debt_risk')
        assert hasattr(breakdown, 'C_cognitive_load')
        assert hasattr(breakdown, 'X_opportunity_cost')
    
    def test_immediate_reward_computed_correctly(
        self,
        optimization_engine,
        sample_transaction,
        traveler_profile,
        sample_card_facts,
    ):
        """Test immediate reward computation."""
        recommendations = optimization_engine.optimize(
            transaction=sample_transaction,
            user_profile=traveler_profile,
            candidate_cards=[sample_card_facts],
        )
        
        breakdown = recommendations[0].utility_score.breakdown
        
        # For 5000 INR at 10 points per 100 = 500 points
        # At 0.50 INR per point (conservative 80%) = 0.40 per point
        # Expected: 500 * 0.40 = 200 INR
        assert breakdown.R_immediate_reward > 0
        assert breakdown.R_immediate_reward < 300  # Reasonable upper bound


class TestWeightPersonalization:
    """Test weight personalization."""
    
    def test_traveler_persona_weights(self, optimization_engine, traveler_profile):
        """Test that traveler persona has correct weight priorities."""
        weights = optimization_engine._compute_weights(traveler_profile)
        
        # Traveler should prioritize future redemption and milestones
        assert weights["delta"] > 0.8  # Future redemption
        assert weights["beta"] > 0.7  # Milestones
        assert weights["gamma"] < 0.5  # Low liquidity concern
    
    def test_debt_stressed_persona_weights(self, optimization_engine):
        """Test debt stressed persona weights."""
        profile = UserProfile(
            user_id="user_456",
            persona=Persona.DEBT_STRESSED,
            liquidity_stress_score=0.8,
            payment_history_score=0.6,
        )
        
        weights = optimization_engine._compute_weights(profile)
        
        # Debt stressed should prioritize liquidity and worry about debt
        assert weights["gamma"] > 0.8  # High liquidity preservation
        assert weights["eta"] > 0.8  # High debt risk concern
        assert weights["delta"] < 0.3  # Low future redemption
    
    def test_liquidity_stress_adjusts_weights(self, optimization_engine):
        """Test that liquidity stress adjusts weights."""
        profile_low_stress = UserProfile(
            user_id="user_789",
            persona=Persona.BALANCED,
            liquidity_stress_score=0.1,
        )
        
        profile_high_stress = UserProfile(
            user_id="user_790",
            persona=Persona.BALANCED,
            liquidity_stress_score=0.9,
        )
        
        weights_low = optimization_engine._compute_weights(profile_low_stress)
        weights_high = optimization_engine._compute_weights(profile_high_stress)
        
        # High stress should increase liquidity and debt weights
        assert weights_high["gamma"] > weights_low["gamma"]
        assert weights_high["eta"] > weights_low["eta"]


class TestConstraintChecking:
    """Test constraint checking."""
    
    def test_inactive_card_fails_hard_constraint(
        self,
        optimization_engine,
        sample_transaction,
        traveler_profile,
        sample_card_facts,
    ):
        """Test that inactive cards are disqualified."""
        sample_card_facts.card_status = "inactive"
        
        recommendations = optimization_engine.optimize(
            transaction=sample_transaction,
            user_profile=traveler_profile,
            candidate_cards=[sample_card_facts],
        )
        
        # Should have no eligible recommendations
        assert len(recommendations) == 0 or not recommendations[0].utility_score.is_eligible
    
    def test_high_utilization_triggers_soft_warning(
        self,
        optimization_engine,
        sample_transaction,
        sample_card_facts,
    ):
        """Test that high utilization triggers soft warning."""
        profile = UserProfile(
            user_id="user_999",
            persona=Persona.BALANCED,
            current_utilization_pct=70.0,  # High utilization
        )
        
        recommendations = optimization_engine.optimize(
            transaction=sample_transaction,
            user_profile=profile,
            candidate_cards=[sample_card_facts],
        )
        
        # Should have soft warnings
        assert len(recommendations[0].utility_score.soft_warnings) > 0


class TestPointValuation:
    """Test point valuation."""
    
    def test_conservative_valuation_lower_than_best(
        self,
        optimization_engine,
    ):
        """Test that conservative valuation is 80% of best."""
        redemption_paths = [
            RedemptionPath(
                path_id="path1",
                path_description="Best path",
                value_per_point_inr=1.0,
                minimum_points=1000,
                conditions=[],
                effective_date="2024-01-01",
            ),
        ]
        
        value = optimization_engine._value_points(
            points=1000,
            reward_unit="points",
            redemption_paths=redemption_paths,
            user_profile=None,
        )
        
        # Should be 80% of 1.0 = 0.80 per point
        # 1000 points * 0.80 = 800
        assert 700 < value < 900
    
    def test_aspirational_valuation_equals_best(
        self,
        optimization_engine,
        traveler_profile,
    ):
        """Test that aspirational valuation uses 100% of best."""
        redemption_paths = [
            RedemptionPath(
                path_id="path1",
                path_description="Best path",
                value_per_point_inr=1.0,
                minimum_points=1000,
                conditions=[],
                effective_date="2024-01-01",
            ),
        ]
        
        value = optimization_engine._value_points_aspirational(
            points=1000,
            reward_unit="points",
            redemption_paths=redemption_paths,
            user_profile=traveler_profile,
        )
        
        # Should be 100% of 1.0 = 1.0 per point
        # 1000 points * 1.0 = 1000
        assert 900 < value < 1100


class TestExplanationGeneration:
    """Test explanation generation."""
    
    def test_explanation_includes_primary_reason(
        self,
        optimization_engine,
        sample_transaction,
        traveler_profile,
        sample_card_facts,
    ):
        """Test that explanation includes primary reason."""
        recommendations = optimization_engine.optimize(
            transaction=sample_transaction,
            user_profile=traveler_profile,
            candidate_cards=[sample_card_facts],
        )
        
        assert recommendations[0].primary_reason
        assert len(recommendations[0].primary_reason) > 0
    
    def test_explanation_includes_secondary_reasons(
        self,
        optimization_engine,
        sample_transaction,
        traveler_profile,
        sample_card_facts,
    ):
        """Test that explanation includes secondary reasons."""
        recommendations = optimization_engine.optimize(
            transaction=sample_transaction,
            user_profile=traveler_profile,
            candidate_cards=[sample_card_facts],
        )
        
        assert len(recommendations[0].secondary_reasons) > 0


# Made with Bob